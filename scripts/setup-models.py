#!/usr/bin/env python3
"""Dual-0.6B local model asset helper for dsh-local-memory."""
from __future__ import annotations

import argparse, hashlib, json, os, platform, re, shutil, stat, sys, tarfile, tempfile, urllib.parse, urllib.request, zipfile
from pathlib import Path, PurePosixPath

GGUF_NAME, RERANK_DIR, LLAMA_DIR, MANIFEST_NAME = (
    "Qwen3-Embedding-0.6B.gguf", "Qwen3-Reranker-0.6B", "llama-server", "manifest.sha256.json"
)
DEFAULT_RERANKER_REPO = "Qwen/Qwen3-Reranker-0.6B"
DEFAULT_EMBED_REPO, DEFAULT_EMBED_FILE = "Qwen/Qwen3-Embedding-0.6B-GGUF", "Qwen3-Embedding-0.6B-Q8_0.gguf"
LLAMA_API_BASE = "https://api.github.com/repos/ggml-org/llama.cpp/releases"
_TAG_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_WIN_CUDA_MAIN_RE = re.compile(r"^llama-[^/\\]*-bin-win-cuda-(?:cu)?(12(?:\.\d+)?)-x64\.zip$", re.I)
_WIN_CUDART_RE = re.compile(r"^cudart-llama[^/\\]*-bin-win-cuda-(?:cu)?(12(?:\.\d+)?)-x64\.zip$", re.I)
_LINUX_BIN_RE = re.compile(r"^llama-[^/\\]*-bin-ubuntu-x64\.(?:tar\.gz|tgz|zip)$", re.I)
_CUDA_DLL_PREFIXES = ("ggml-cuda", "cudart", "cublas", "cusparse", "cufft", "curand", "nvrtc")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def validate_https_url(url: str, *, allow_query: bool = True) -> str:
    raw = (url or "").strip()
    if not raw or any(ch.isspace() or ord(ch) < 32 for ch in raw):
        raise ValueError(f"Invalid URL: {url!r}")
    p = urllib.parse.urlsplit(raw)
    if p.scheme != "https" or not p.hostname or p.username is not None or p.password is not None:
        raise ValueError(f"Only https:// URLs without credentials are allowed: {url!r}")
    if not allow_query and (p.query or p.fragment):
        raise ValueError("Mirror URL must not include query or fragment")
    return raw if allow_query else raw.rstrip("/")

def validate_llama_tag(tag: str) -> str:
    clean = (tag or "latest").strip()
    if clean != "latest" and not _TAG_RE.match(clean):
        raise ValueError(f"Invalid --llama-tag: {tag!r}")
    return clean

def release_api_url(tag: str) -> str:
    clean = validate_llama_tag(tag)
    return f"{LLAMA_API_BASE}/latest" if clean == "latest" else f"{LLAMA_API_BASE}/tags/{clean}"

def _atomic_write(dst: Path, writer) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.name}.", suffix=".tmp")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        writer(tmp)
        with tmp.open("r+b") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

def _atomic_copy(src: Path, dst: Path) -> None:
    _atomic_write(dst, lambda tmp: shutil.copyfile(src, tmp))


def _safe_target(raw: str, dest_root: Path, *, strip_dot_slash: bool = False) -> Path:
    if not raw or "\x00" in raw or "\\" in raw or ":" in raw or raw.startswith("/"):
        raise ValueError(f"Unsafe archive path: {raw!r}")
    norm = raw
    while strip_dot_slash and norm.startswith("./"):
        norm = norm[2:]
    norm = norm.rstrip("/")
    rel = PurePosixPath(norm)
    if not norm or rel.is_absolute() or any(part in ("", ".", "..") for part in norm.split("/")):
        raise ValueError(f"Archive path traversal rejected: {raw!r}")
    target = (dest_root / Path(*rel.parts)).resolve()
    if not target.is_relative_to(dest_root):
        raise ValueError(f"Archive target escapes destination: {raw!r}")
    return target

def _copy_stream(src, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with src, target.open("wb") as out:
        shutil.copyfileobj(src, out, 1 << 20)


def safe_extract_archive(archive: Path, dest_dir: Path) -> list[Path]:
    """Validate every archive member (rejecting traversal/symlinks) before writing anything."""
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    low = archive.name.lower()
    if low.endswith(".zip"):
        with zipfile.ZipFile(archive, "r") as zf:
            entries = []
            for info in zf.infolist():
                if stat.S_ISLNK(info.external_attr >> 16):
                    raise ValueError(f"Zip symlink rejected: {info.filename!r}")
                target = _safe_target(info.filename, dest_root)
                if not info.is_dir():
                    entries.append((info, target))
            for info, target in entries:
                _copy_stream(zf.open(info, "r"), target)
            return [t for _, t in entries]
    if low.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive, "r:*") as tf:
            members = []
            for info in tf.getmembers():
                if info.name in (".", "./") and info.isdir():
                    continue
                if info.issym() or info.islnk() or info.isdev() or info.isfifo() or not (info.isfile() or info.isdir()):
                    raise ValueError(f"Unsafe tar member type rejected: {info.name!r}")
                target = _safe_target(info.name, dest_root, strip_dot_slash=True)
                if info.isfile():
                    members.append((info, target))
            for info, target in members:
                if (src := tf.extractfile(info)) is None:
                    raise ValueError(f"Cannot read tar member: {info.name!r}")
                _copy_stream(src, target)
            return [t for _, t in members]
    raise ValueError(f"Unsupported archive format: {archive.name}")


def select_llama_assets(assets: list[dict], *, plat: str | None = None) -> list[tuple[str, str, str]]:
    target_os = plat or ("nt" if os.name == "nt" else sys.platform)
    if target_os == "nt":
        vkey = lambda item: tuple(int(p) for p in item[0].split("."))
        mains = sorted(((m.group(1), a["name"], a["browser_download_url"])
                        for a in assets if (m := _WIN_CUDA_MAIN_RE.match(a.get("name", "")))), key=vkey, reverse=True)
        if not mains:
            raise RuntimeError("No Windows CUDA 12 llama-server zip found in release assets. Pass --llama-tag <release-tag> with CUDA 12 builds, or omit local models for CPU-only L3 FTS5 mode.")
        ver, main_name, main_url = mains[0]
        cudarts = sorted(((m.group(1), a["name"], a["browser_download_url"])
                          for a in assets if (m := _WIN_CUDART_RE.match(a.get("name", "")))), key=vkey, reverse=True)
        exact = [c for c in cudarts if c[0] == ver] or cudarts
        return [("main", main_name, main_url)] + ([("cudart", exact[0][1], exact[0][2])] if exact else [])
    arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
    pat = _LINUX_BIN_RE if target_os.startswith("linux") else re.compile(rf"^llama-[^/\\]*-bin-macos-{arch}\.(?:tar\.gz|tgz|zip)$", re.I)
    for a in assets:
        if pat.match(a.get("name", "")):
            return [("main", a["name"], a["browser_download_url"])]
    raise RuntimeError(f"No llama-server archive found for platform {target_os}")


def place_llama_files(extracted: list[Path], root: Path, *, role: str, plat: str | None = None) -> None:
    target_os = plat or ("nt" if os.name == "nt" else sys.platform)
    base = root / LLAMA_DIR
    base.mkdir(parents=True, exist_ok=True)
    if target_os == "nt":
        cuda_dir = base / "cuda_v12"
        cuda_dir.mkdir(parents=True, exist_ok=True)
        for src in extracted:
            low = src.name.lower()
            if role == "cudart" and low.endswith(".dll"):
                _atomic_copy(src, cuda_dir / src.name)
            elif role != "cudart" and low == "llama-server.exe":
                _atomic_copy(src, base / "llama-server.exe")
            elif role != "cudart" and low.endswith(".dll"):
                _atomic_copy(src, (cuda_dir if low.startswith(_CUDA_DLL_PREFIXES) else base) / src.name)
        if (base / "llama.dll").is_file() and not (base / "libllama.dll").is_file():
            _atomic_copy(base / "llama.dll", base / "libllama.dll")
        return
    for src in extracted:
        if src.name == "llama-server" or ".so" in src.name or src.name.endswith(".dylib"):
            dst = base / src.name
            _atomic_copy(src, dst)
            if src.name == "llama-server":
                dst.chmod(0o755)


def download_llama(root: Path, tag: str) -> None:
    if tag == "latest":
        print("Note: --llama-tag latest resolves dynamically; pin --llama-tag <release-tag> for reproducible installs.", file=sys.stderr)
    req = urllib.request.Request(validate_https_url(release_api_url(tag)),
                                 headers={"Accept": "application/vnd.github+json", "User-Agent": "dsh-local-memory-setup"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        release = json.loads(resp.read().decode("utf-8"))
    with tempfile.TemporaryDirectory(prefix="dsh-llama-dl-") as td:
        tmp, stage_root = Path(td), Path(td) / "stage"
        for role, name, url in select_llama_assets(release.get("assets") or []):
            arc = tmp / Path(name).name
            dl = urllib.request.Request(validate_https_url(url), headers={"User-Agent": "dsh-local-memory-setup"})
            with urllib.request.urlopen(dl, timeout=120) as resp, arc.open("wb") as out:
                shutil.copyfileobj(resp, out, 1 << 20)
            place_llama_files(safe_extract_archive(arc, tmp / f"ext-{role}"), stage_root, role=role)
        staged_base = stage_root / LLAMA_DIR
        exe = staged_base / ("llama-server.exe" if os.name == "nt" else "llama-server")
        staged_files = [p for p in sorted(staged_base.rglob("*")) if p.is_file() or p.is_symlink()]
        if not exe.is_file() or any(p.is_symlink() or p.stat().st_size == 0 for p in staged_files):
            raise RuntimeError("Staged llama-server extraction failed validation; aborting copy into model root")
        for src in staged_files:
            dst = root / LLAMA_DIR / src.relative_to(staged_base)
            _atomic_copy(src, dst)
            if os.name != "nt" and src.name == "llama-server":
                dst.chmod(0o755)


def collect_asset_files(root: Path) -> list[Path]:
    found = [root / GGUF_NAME] if (root / GGUF_NAME).is_file() else []
    for folder in (root / LLAMA_DIR, root / RERANK_DIR):
        if folder.is_dir():
            found.extend(p for p in sorted(folder.rglob("*")) if p.is_file() and ".cache" not in p.relative_to(root).parts)
    return sorted(found, key=lambda p: p.relative_to(root).as_posix())

def generate_manifest(root: Path) -> Path:
    shutil.rmtree(root / RERANK_DIR / ".cache", ignore_errors=True)
    files = collect_asset_files(root)
    if not files:
        raise SystemExit(f"No model assets found under {root}")
    mapping = {item.relative_to(root).as_posix(): sha256_file(item) for item in files}
    manifest_path = root / MANIFEST_NAME
    payload = json.dumps({"version": 1, "files": mapping}, indent=2, sort_keys=True) + "\n"
    _atomic_write(manifest_path, lambda tmp: tmp.write_text(payload, encoding="utf-8"))
    print(f"Wrote {manifest_path} ({len(mapping)} files)")
    return manifest_path

def verify_root(root: Path) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
    from sandbox_v2.model_supervisor import inspect_model_assets
    report = inspect_model_assets(root)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get("ok") else 1

def _hf_hub():
    try:
        import huggingface_hub
        return huggingface_hub
    except ImportError:
        raise SystemExit("Install download helper first: pip install -r requirements-setup.txt (or pip install huggingface_hub)")

def download_reranker(root: Path, repo_id: str) -> None:
    target = root / RERANK_DIR
    target.mkdir(parents=True, exist_ok=True)
    _hf_hub().snapshot_download(repo_id=repo_id, local_dir=str(target), ignore_patterns=["*.msgpack", "*.h5", "*.ot", ".git*"])
    shutil.rmtree(target / ".cache", ignore_errors=True)

def download_embed(root: Path, repo_id: str, filename: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    dest = root / GGUF_NAME
    _atomic_copy(Path(_hf_hub().hf_hub_download(repo_id=repo_id, filename=filename)), dest)
    return dest


def build_plan(args: argparse.Namespace, root: Path, hf_endpoint: str) -> dict:
    llama_step = {"step": "download_llama", "tag": args.llama_tag, "api_url": release_api_url(args.llama_tag),
                  "platform": "win-cuda-12" if os.name == "nt" else sys.platform, "target": str(root / LLAMA_DIR)}
    if args.llama_tag == "latest":
        llama_step["note"] = "Pin --llama-tag <release-tag> for reproducible installs."
    actions = [
        step for cond, step in (
            (args.download_reranker, {"step": "download_reranker", "repo": args.reranker_repo, "url": f"{hf_endpoint}/{args.reranker_repo}", "target": str(root / RERANK_DIR)}),
            (args.download_embed, {"step": "download_embed", "repo": args.embed_repo, "filename": args.embed_file, "url": f"{hf_endpoint}/{args.embed_repo}/resolve/main/{args.embed_file}", "target": str(root / GGUF_NAME)}),
            (args.download_llama, llama_step),
            (args.generate_manifest, {"step": "generate_manifest", "target": str(root / MANIFEST_NAME)}),
        ) if cond
    ]
    if args.verify or not actions:
        actions.append({"step": "verify", "target": str(root / MANIFEST_NAME)})
    return {"dry_run": True, "model_root": str(root), "hf_endpoint": hf_endpoint, "actions": actions}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Verify or prepare dual-0.6B local model assets.")
    p.add_argument("--model-root", type=Path, default=Path(os.getenv("DSH_MEM_MODEL_ROOT") or Path.home() / ".dsh" / "memory" / "models"))
    for fl in ("--generate-manifest", "--verify", "--download-reranker", "--download-embed", "--download-llama", "--download-all", "--dry-run"):
        p.add_argument(fl, action="store_true")
    for fl, df in (("--reranker-repo", DEFAULT_RERANKER_REPO), ("--embed-repo", DEFAULT_EMBED_REPO), ("--embed-file", DEFAULT_EMBED_FILE), ("--llama-tag", "latest"), ("--hf-mirror", None)):
        p.add_argument(fl, default=df)
    args = p.parse_args(argv)
    if args.download_all:
        args.download_reranker = args.download_embed = args.download_llama = args.generate_manifest = args.verify = True
    try:
        args.llama_tag = validate_llama_tag(args.llama_tag)
        hf_endpoint = validate_https_url(args.hf_mirror, allow_query=False) if args.hf_mirror is not None else (os.getenv("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    root = args.model_root.expanduser().resolve()
    if args.dry_run:
        print(json.dumps(build_plan(args, root, hf_endpoint), indent=2, ensure_ascii=False))
        return 0
    if args.hf_mirror is not None:
        os.environ["HF_ENDPOINT"] = hf_endpoint
    ran = [fn() for cond, fn in (
        (args.download_reranker, lambda: download_reranker(root, args.reranker_repo)),
        (args.download_embed, lambda: download_embed(root, args.embed_repo, args.embed_file)),
        (args.download_llama, lambda: download_llama(root, args.llama_tag)),
        (args.generate_manifest, lambda: generate_manifest(root)),
    ) if cond]
    return verify_root(root) if (args.verify or not ran) else 0


if __name__ == "__main__":
    raise SystemExit(main())
