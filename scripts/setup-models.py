#!/usr/bin/env python3
"""Dual-0.6B local model asset helper for dsh-local-memory.

Supports:
  - Inspecting and verifying an existing model root against manifest.sha256.json
  - Generating manifest.sha256.json for locally downloaded Qwen3-Embedding-0.6B.gguf,
    llama-server/, and Qwen3-Reranker-0.6B/
  - Optional download of Qwen/Qwen3-Reranker-0.6B via huggingface_hub
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

GGUF_NAME = "Qwen3-Embedding-0.6B.gguf"
RERANK_DIR = "Qwen3-Reranker-0.6B"
LLAMA_DIR = "llama-server"
MANIFEST_NAME = "manifest.sha256.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_asset_files(root: Path) -> list[Path]:
    found: list[Path] = []
    gguf = root / GGUF_NAME
    if gguf.is_file():
        found.append(gguf)
    for folder_name in (LLAMA_DIR, RERANK_DIR):
        folder = root / folder_name
        if folder.is_dir():
            for p in sorted(folder.rglob("*")):
                if p.is_file() and ".cache" not in p.parts:
                    found.append(p)
    return sorted(found, key=lambda p: p.relative_to(root).as_posix())


def generate_manifest(root: Path) -> Path:
    files = collect_asset_files(root)
    if not files:
        raise SystemExit(f"No model assets found under {root}")
    mapping: dict[str, str] = {}
    for item in files:
        rel = item.relative_to(root).as_posix()
        mapping[rel] = sha256_file(item)
    manifest_path = root / MANIFEST_NAME
    manifest_path.write_text(
        json.dumps({"version": 1, "files": mapping}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {manifest_path} ({len(mapping)} files)")
    return manifest_path


def verify_root(root: Path) -> int:
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root / "runtime"))
    from sandbox_v2.model_supervisor import inspect_model_assets

    report = inspect_model_assets(root)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get("ok") else 1


def download_reranker(root: Path, repo_id: str) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit(
            "Install huggingface_hub first: pip install huggingface_hub"
        )
    target = root / RERANK_DIR
    target.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {repo_id} -> {target} ...")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(target),
        ignore_patterns=["*.msgpack", "*.h5", "*.ot", ".git*"],
    )
    print("Download complete.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify or prepare dual-0.6B local model assets.")
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path(os.getenv("DSH_MEM_MODEL_ROOT") or Path.home() / ".dsh" / "memory" / "models"),
        help="Target directory holding Qwen3-Embedding-0.6B.gguf, llama-server/, and Qwen3-Reranker-0.6B/",
    )
    parser.add_argument("--generate-manifest", action="store_true", help="Compute SHA-256 manifest.sha256.json")
    parser.add_argument("--verify", action="store_true", help="Verify manifest and required dual-0.6B files")
    parser.add_argument("--download-reranker", action="store_true", help="Download Qwen/Qwen3-Reranker-0.6B via HF Hub")
    parser.add_argument("--reranker-repo", default="Qwen/Qwen3-Reranker-0.6B", help="HuggingFace repo ID for reranker")
    args = parser.parse_args()

    root = args.model_root.expanduser().resolve()
    if args.download_reranker:
        download_reranker(root, args.reranker_repo)
    if args.generate_manifest:
        generate_manifest(root)
    if args.verify or not (args.download_reranker or args.generate_manifest):
        return verify_root(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
