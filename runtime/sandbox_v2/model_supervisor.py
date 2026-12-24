"""The two local retrieval capabilities. Model traffic never goes through a proxy."""
import hashlib
import http.client
import importlib.util
import json
import math
import os
from pathlib import Path
import secrets
import socket
import sqlite3
import struct
import sys
import threading
import time
import weakref
import tempfile
from contextlib import closing
from dataclasses import dataclass, field

from .runtime_win import Job, Nvml

HERE = Path(__file__).resolve().parent
GGUF = "Qwen3-Embedding-0.6B.gguf"
BACKEND = "local-llama-qwen3-0.6b-06507c7b"
GOLD_TEXT = "The local memory engine indexes technical preferences and project notes."


MANIFEST = "manifest.sha256.json"
RERANK = "Qwen3-Reranker-0.6B"
_LLAMA_REQUIRED = (
    {"llama-server/llama-server.exe", "llama-server/cuda_v12/ggml-cuda.dll",
     "llama-server/libllama.dll", "llama-server/ggml.dll"}
    if os.name == "nt"
    else {"llama-server/llama-server"}
)
REQUIRED = {GGUF, *_LLAMA_REQUIRED,
            *(RERANK + "/" + name for name in
              ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"))}


class ModelAssetError(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__(json.dumps(report, sort_keys=True))


def model_candidates(model_asset_root=None):
    explicit = model_asset_root if model_asset_root is not None else os.getenv("DSH_MEM_MODEL_ROOT")
    if explicit is not None:
        return [Path(explicit)]
    # Bound discovery to this installation when DSH_MEM_MODEL_ROOT is unset.
    candidates = [HERE / "models", HERE.parent / "models"]
    local = next((p for p in HERE.parents if p.name == ".local"), None)
    if local:
        candidates.extend([local / "models", local.parent / "models"])
        if local.parent.name == "workspace":
            candidates.append(local.parent.parent / "models")
    return list(dict.fromkeys(candidates))


def inspect_model_assets(model_asset_root=None):
    """Offline check. Never follow a manifest path outside the selected asset directory."""
    candidates = model_candidates(model_asset_root)
    root = next((p for p in candidates if p.is_absolute() and (p / MANIFEST).is_file()), candidates[0])
    report = dict(ok=False, root=str(root.absolute()), searched=[str(p.absolute()) for p in candidates],
                  exists=root.is_absolute() and root.is_dir(), checked=0, missing=[], mismatched=[])
    if not root.is_absolute():
        return dict(report, error="absolute_model_root_required")
    root = root.resolve()
    report["root"] = str(root)
    manifest = root / MANIFEST
    if not manifest.is_file():
        return dict(report, error="manifest_missing", missing=[MANIFEST])
    try:
        if manifest.resolve() != manifest:
            raise ValueError
        content = manifest.read_bytes()
        report["manifestSha256"] = hashlib.sha256(content).hexdigest()
        files = json.loads(content)["files"]
        if not isinstance(files, dict):
            raise ValueError
        for name, digest in files.items():
            rel = Path(name)
            if (rel.anchor or ".." in rel.parts or rel.as_posix() != name or ":" in name
                    or not isinstance(digest, str) or len(digest) != 64
                    or not (name == GGUF or name.startswith(("llama-server/", RERANK + "/")))):
                raise ValueError
        required = REQUIRED.union(files)
        for folder in (root / "llama-server", root / RERANK):
            if folder.resolve() != folder:
                raise ValueError
            required.update(p.relative_to(root).as_posix() for p in folder.rglob("*") if p.is_file())
        for name in sorted(required):
            asset = root / name
            if asset.resolve() != asset or not asset.resolve().is_relative_to(root):
                raise ValueError
            if not asset.is_file() or name not in files:
                report["missing"].append(name)
                continue
            with asset.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            report["checked"] += 1
            if actual != files[name].lower():
                report["mismatched"].append(name)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        return dict(report, error="invalid_model_manifest")
    report["ok"] = not (report["missing"] or report["mismatched"])
    return report


def resolve_model_root(model_asset_root=None):
    report = inspect_model_assets(model_asset_root)
    if not report["ok"]:
        raise ModelAssetError(report)
    return Path(report["root"])


def verify_files(model_asset_root=None):
    report = inspect_model_assets(model_asset_root)
    if not report["ok"]:
        raise ModelAssetError(report)
    return report["checked"]


def cosine(a, b):
    if not a or len(a) != len(b):
        raise ValueError("dimension mismatch")
    value = math.fsum(x*y for x,y in zip(a,b)) / math.sqrt(math.fsum(x*x for x in a)*math.fsum(y*y for y in b))
    if not math.isfinite(value):
        raise ValueError("invalid cosine")
    return min(1., value)


def verify_ollama_vector_compat(embed_client, db_path):
    uri = Path(db_path).resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        rows = conn.execute("SELECT c.text,v.dim,v.vec FROM vectors v LEFT JOIN chunks c ON c.id=v.chunk_id "
                            "WHERE v.backend='local-0.6b' ORDER BY v.chunk_id").fetchall()
    from .core import security, text as core_text
    scores, failed, guarded = [], 0, 0
    for text, dim, blob in rows:
        if not text or security.contains_credential(text):
            guarded += 1
            continue
        try:
            vector = embed_client.embed([text], timeout=5)[0]
            scores.append(cosine(vector, struct.unpack(f"<{dim}f", blob)))
        except (core_text.BackendUnavailable, RuntimeError, ValueError, TypeError, ArithmeticError, struct.error, OSError, IndexError):
            failed += 1
    ok = bool(scores and not failed and not guarded and min(scores) >= .9999)
    return dict(total=len(rows), compared=len(scores), failed=failed, guarded=guarded, threshold=.9999,
                min=min(scores, default=None), mean=math.fsum(scores)/len(scores) if scores else None,
                below=sum(s < .9999 for s in scores), compatible=ok, b5_full_rebuild=not ok)


def random_port():
    while True:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            if port not in (11434, 18771):
                return port


@dataclass(frozen=True)
class Endpoint:
    port: int
    key: str = field(repr=False)
    _local: threading.local = field(default_factory=threading.local, init=False, repr=False, compare=False)
    _clients: weakref.WeakSet = field(default_factory=weakref.WeakSet, init=False, repr=False, compare=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)
    _closed: threading.Event = field(default_factory=threading.Event, init=False, repr=False, compare=False)

    def close(self):
        with self._lock:
            self._closed.set()
            for conn in list(self._clients):
                conn.close()
            self._clients.clear()

    def request(self, path, payload=None, timeout=2):
        if self.port in (11434, 18771) or timeout <= 0:
            raise TimeoutError("unavailable endpoint")
        end = time.monotonic() + timeout
        body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
        def remaining():
            seconds = end - time.monotonic()
            if seconds <= 0 or self._closed.is_set():
                raise TimeoutError("endpoint deadline")
            return seconds

        for attempt in range(2):
            with self._lock:
                conn = getattr(self._local, "conn", None)
                if conn is None:
                    conn = self._local.conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=remaining())
                    self._clients.add(conn)
            try:
                conn.timeout = remaining()
                sock = conn.sock
                if sock:
                    sock.settimeout(conn.timeout)
                conn.request("GET" if body is None else "POST", path, body,
                             {"Content-Type":"application/json", "Authorization":"Bearer " + self.key})
                sock = conn.sock
                if sock is None:
                    raise ConnectionAbortedError("endpoint unloaded")
                sock.settimeout(remaining())
                with conn.getresponse() as response:
                    if response.status != 200:
                        raise OSError(f"model http {response.status}")
                    sock = conn.sock
                    if sock:
                        sock.settimeout(remaining())
                    raw = response.read()
                remaining()
                return json.loads(raw)
            except (ConnectionError, http.client.BadStatusLine, http.client.IncompleteRead):
                conn.close()
                self._local.conn = None
                if attempt or path not in ("/health", "/v1/embeddings", "/rerank"):
                    raise
            except BaseException:
                conn.close()
                self._local.conn = None
                raise

    def embeddings(self, texts, timeout):
        data = self.request("/v1/embeddings", {"input": texts, "model":"qwen3"}, timeout)["data"]
        return [item["embedding"] for item in sorted(data, key=lambda item:item["index"])]


class HotPath:
    def __init__(self, threshold=220, alpha=.25):
        self.threshold, self.alpha = threshold, alpha
        self.reset()

    def reset(self):
        self.ewma, self.slow, self.retry_at = None, False, 0.
        self.consecutive_timeouts = 0

    def observe(self, ms, failed=False, now=None):
        self.ewma = ms if self.ewma is None else self.ewma + self.alpha*(ms-self.ewma)
        if self.ewma > self.threshold:
            self.slow = True
        elif self.ewma < self.threshold*.8:
            self.slow = False
        self.consecutive_timeouts = self.consecutive_timeouts + 1 if failed == "rerank_timeout" else 0
        # Older callers use True for an unavailable service.
        if failed is True or failed == "rerank_unavailable" or self.consecutive_timeouts >= 2:
            self.retry_at = (time.monotonic() if now is None else now) + 15

    def level(self, allowed, ready, now=None):
        if not allowed:
            return "L3"
        if not ready or (time.monotonic() if now is None else now) < self.retry_at:
            return "L2"
        return "L1" if self.slow else "L0"


class Pressure:
    def __init__(self):
        self.shed = False
        self.since = None

    def sample(self, free, now, allowed=True):
        if free is None or not (free > 6144 if self.shed else free < 2560):
            self.since = None
        elif self.since is None:
            self.since = now
        elif now-self.since >= (60 if self.shed else 20) and (not self.shed or allowed):
            self.since = None
            self.shed = not self.shed
            return "unload" if self.shed else "restore"


def torch_python():
    if os.getenv("MEM_RERANK_PYTHON"):
        return os.environ["MEM_RERANK_PYTHON"]
    if importlib.util.find_spec("torch"):
        return sys.executable
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        cand = Path(local_app) / "Programs/Python/Python313/python.exe"
        if cand.is_file():
            return str(cand)
    return sys.executable


class ModelSupervisor:
    def __init__(self, rerank_dir=None, *, nvml_probe=None, allowed=lambda: True,
                 load_allowed=lambda: True, monitor=True, model_asset_root=None):
        self.model_asset_root = model_asset_root
        self.rerank_dir = rerank_dir
        self.allowed, self.load_allowed = allowed, load_allowed
        self.pressure, self.hot = Pressure(), HotPath()
        self.probe, self.monitor = nvml_probe, monitor
        self._native = self._thread = self.job = None
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self.children, self.endpoints, self.starts = {}, {}, []
        self.golden_cos = self.verified = None
        self._base_mib = None

    def ready(self, name):
        child = self.children.get(name)
        return bool(name in self.endpoints and child and child.alive())

    def endpoint(self, name):
        if self._stop.is_set() or not self.allowed() or not self.ready(name):
            raise RuntimeError("model unavailable")
        ep = self.endpoints.get(name)
        if ep is None:
            raise RuntimeError("unloaded")
        return ep

    def _command(self, name, ep):
        report = inspect_model_assets(self.model_asset_root)
        if not report["ok"]:
            raise ModelAssetError(report)
        root = Path(report["root"])
        if self.rerank_dir and Path(self.rerank_dir).resolve() != root / RERANK:
            raise ModelAssetError(dict(report, ok=False, error="unverified_reranker"))
        self.verified = report["checked"]
        tmp = Path(tempfile.gettempdir()) / "dsh-memory-models-tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, TMP=str(tmp), TEMP=str(tmp), TMPDIR=str(tmp), PYTHONDONTWRITEBYTECODE="1",
                   CUDA_CACHE_DISABLE="1", HF_HOME=str(tmp/"hf"), TORCH_HOME=str(tmp/"torch"),
                   HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1",
                   TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="0", PYTHONUTF8="1")
        args = ["--host", "127.0.0.1", "--port", str(ep.port)]
        if name == "embed":
            base = root/"llama-server"
            if os.name == "nt":
                cuda = base/"cuda_v12"
                env["PATH"] = os.pathsep.join([str(cuda), str(base), env.get("PATH", "")])
                env["GGML_BACKEND_PATH"] = str(cuda/"ggml-cuda.dll")
                exe, cwd = base/"llama-server.exe", cuda
            else:
                exe, cwd = base/"llama-server", base
            return [str(exe), "-m", str(root/GGUF), "-ngl", "99",
                    "--embeddings", "--pooling", "last", "--ctx-size", "1024", "--batch-size", "2048",
                    "--ubatch-size", "2048", "--parallel", "1", "--flash-attn", "on",
                    *args, "--api-key", ep.key], env, cwd
        env["B4_RERANK_KEY"] = ep.key
        if self._base_mib is not None:
            env["B6_BASE_FREE_MIB"] = str(self._base_mib)
        return [torch_python(), "-B", str(HERE.parent/"reranker_service.py"), *args,
                "--model-dir", str(root / RERANK)], env, root

    def _check(self, name, ep):
        if name == "embed":
            vec = ep.embeddings([GOLD_TEXT], 5)[0]
            if len(vec) != 1024 or not all(map(math.isfinite, vec)) or not any(vec):
                raise ValueError("invalid embedding output")
            gold_path = HERE / "embed_gold.json"
            if os.getenv("DSH_MEM_SKIP_GOLD_VERIFY") != "1" and gold_path.is_file():
                expected = json.loads(gold_path.read_bytes())
                self.golden_cos = cosine(vec, expected)
                if self.golden_cos < .999:
                    raise ValueError("golden embedding mismatch")
            else:
                self.golden_cos = 1.0
        elif ep.request("/health")["dtype"] != "torch.bfloat16":
            raise ValueError("reranker dtype")

    def ensure(self, name):
        if name not in ("embed","rerank"):
            raise ValueError(name)
        with self._lock:
            if self._stop.is_set() or not self.allowed() or (name == "rerank" and self.pressure.shed):
                return None
            if self.ready(name):
                return self.endpoints[name]
            self.unload(name)
            if not self.children:
                try:
                    with closing(Nvml()) as nv:
                        self._base_mib = nv()
                except OSError:
                    self._base_mib = None
            ep = Endpoint(random_port(), secrets.token_hex(32))
            argv, env, cwd = self._command(name, ep)
            if self._stop.is_set() or not self.allowed():
                return None
            if not self.job:
                self.job = Job()
            child = self.children[name] = self.job.spawn(argv, env, cwd)
            self.starts.append((name, child.pid, ep.port))
            try:
                end = time.monotonic()+75
                last = None
                while child.alive() and time.monotonic()<end and self.allowed() and not self._stop.wait(.1):
                    try:
                        self._check(name, ep)
                    except (OSError, http.client.HTTPException) as e:
                        last = e
                        continue
                    self.endpoints[name] = ep
                    if name == "rerank":
                        self.hot.reset()
                        if self.monitor and not self._thread:
                            self._thread = threading.Thread(target=self._watch, daemon=True, name="nvml-pressure")
                            self._thread.start()
                    return ep
                raise RuntimeError(f"{name} failed startup, alive={child.alive()}") from last
            except BaseException:
                ep.close()
                self.unload(name)
                raise

    def unload(self, name):
        with self._lock:
            ep = self.endpoints.pop(name, None)
            if ep:
                ep.close()
            if name in self.children:
                self.children[name].stop()
                del self.children[name]

    def tick(self, now=None):
        if not self.allowed() or self._stop.is_set():
            self.pressure.since = None
            return
        try:
            if self.probe is None:
                self.probe = self._native = Nvml()
            free = self.probe()
        except OSError:
            free = None
        action = self.pressure.sample(free, time.monotonic() if now is None else now, self.load_allowed())
        if action == "unload":
            self.unload("rerank")
        elif action == "restore":
            self.ensure("rerank")
        return action

    def _watch(self):
        while not self._stop.wait(1):
            try:
                self.tick()
            except (RuntimeError, ValueError, OSError):
                self.pressure.since = None

    def close(self):
        self._stop.set()
        if self._thread:
            self._thread.join()
        with self._lock:
            if self.job:
                self.job.close()
            for name in list(self.children):
                self.unload(name)
            if self._native:
                self._native.close()
                self._native = None
