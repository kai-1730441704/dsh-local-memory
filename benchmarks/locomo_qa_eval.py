#!/usr/bin/env python3
"""Stdlib-only LoCoMo end-to-end QA evaluator (Token-F1/EM + OpenAI-compatible Reader & Judge).

Implements:
- Official Snap Research LoCoMo Token-F1 & Exact Match (NFKC, lowercase, punctuation &
  {a, an, the, and} stripping, PorterStemmer when nltk is installed or a documented stdlib
  suffix normalizer, Counter F1, and Cat 1 comma-split multi-answer max-match).
- OpenAI-compatible HTTP client via urllib.request only (zero third-party deps).
- Fixed SHA-256-hashed Reader & binary Judge prompts (separate Cat 1-4 and Cat 5 rubrics).
- Deterministic on-disk JSONL cache, hard USD budget cap, --dry-run-cost estimator,
  Wilson 95% confidence intervals, tracked-repo path refusal, and API-key leak guards.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import string
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

try:
    from nltk.stem import PorterStemmer as _NltkPorterStemmer

    _STEMMER = _NltkPorterStemmer()
    STEMMER_BACKEND = "nltk.PorterStemmer"
except Exception:
    _STEMMER = None
    STEMMER_BACKEND = "stdlib_suffix_normalizer_v1"

# Pinned prompts (SHA-256 hashed into benchmark provenance).
READER_SYSTEM_PROMPT = (
    "You are a precise memory-based question answering assistant. "
    "Answer the user's question using ONLY the provided chronological conversation memory excerpts.\n"
    "Rules:\n"
    "1. Pay close attention to session dates, timestamps, and any annotated anchored dates "
    "(e.g. (=2023-05-07) or (~2023-05-07)) when resolving relative time expressions such as "
    "'yesterday', 'last week', 'next month', or 'two years ago'.\n"
    "2. Give a concise, direct factual answer (a short phrase, date, entity, or brief sentence).\n"
    "3. If the question asks for multiple items, activities, places, or events (multi-hop/list), "
    "provide an exhaustive comma-separated list of all matching items supported by the excerpts.\n"
    "4. Check speaker and entity attribution carefully. If the excerpts do not contain the answer, "
    "attribute the event to a different person, or rely on an unverified/false premise, abstain "
    "by replying exactly: Not mentioned in the conversation.\n"
    "5. Never fabricate or extrapolate facts unsupported by the excerpts."
)

JUDGE_SYSTEM_PROMPT_ANSWERABLE = (
    "You are a strict, impartial benchmark grader evaluating a memory QA system.\n"
    "Compare the Model Answer against the Gold Answer for the given Question.\n"
    "Scoring rubric:\n"
    "- Return {\"verdict\": 1} if the Model Answer is factually consistent with and captures "
    "the essential information of the Gold Answer (allow equivalent wording, synonyms, and "
    "equivalent calendar date formats such as 'May 7, 2023' vs '7 May 2023').\n"
    "- Return {\"verdict\": 0} if the Model Answer is wrong, contradicts the Gold Answer, "
    "omits required items from a multi-part Gold Answer, invents unsupported details, or "
    "abstains when the Gold Answer provides a concrete answer.\n"
    "Respond ONLY with a single JSON object: {\"verdict\": 1} or {\"verdict\": 0}."
)

JUDGE_SYSTEM_PROMPT_ADVERSARIAL = (
    "You are a strict, impartial benchmark grader evaluating abstention on an unanswerable "
    "adversarial question (false or speaker-swapped premise).\n"
    "You are given the Question, a False Adversarial Distractor Answer (which is WRONG and "
    "must NOT be endorsed), and the Model Answer.\n"
    "Scoring rubric:\n"
    "- Return {\"verdict\": 1} ONLY if the Model Answer clearly abstains (e.g. states it is not "
    "mentioned, unknown, unverified, or not in the conversation) OR explicitly rejects/corrects "
    "the false premise without claiming the false distractor.\n"
    "- Return {\"verdict\": 0} if the Model Answer endorses the false premise, states the "
    "distractor answer, or hallucinates a concrete answer.\n"
    "Respond ONLY with a single JSON object: {\"verdict\": 1} or {\"verdict\": 0}."
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


READER_PROMPT_SHA256 = _sha256_text(READER_SYSTEM_PROMPT)
JUDGE_ANSWERABLE_PROMPT_SHA256 = _sha256_text(JUDGE_SYSTEM_PROMPT_ANSWERABLE)
JUDGE_ADVERSARIAL_PROMPT_SHA256 = _sha256_text(JUDGE_SYSTEM_PROMPT_ADVERSARIAL)
PROMPT_SHA256 = _sha256_text(
    "\n---\n".join(
        [READER_SYSTEM_PROMPT, JUDGE_SYSTEM_PROMPT_ANSWERABLE, JUDGE_SYSTEM_PROMPT_ADVERSARIAL]
    )
)

# Conservative USD prices per 1M tokens (input_per_1m, output_per_1m).
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "deepseek-chat": (0.27, 1.10),
    "deepseek-reasoner": (0.55, 2.19),
}
DEFAULT_PRICING_USD_PER_1M = (0.50, 1.50)

_PUNCT_CHARS = set(string.punctuation) | {"\u2018", "\u2019", "\u201c", "\u201d", "\u2013", "\u2014", "\u2026"}
_ARTICLES_RE = re.compile(r"\b(?:a|an|the|and)\b")
_VOWEL_RE = re.compile(r"[aeiouy]")
_SECRET_PATTERNS = (
    re.compile(r"\bsk-(?:proj-|ant-|or-v1-)?[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{16,}\b", re.IGNORECASE),
    re.compile(r"\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
)


class SecretLeakError(ValueError):
    """Raised when an API key or secret token pattern is detected in output data."""


class BudgetExceededError(RuntimeError):
    """Raised when estimated LLM API spend would exceed --max-cost-usd."""


def _stdlib_stem(word: str) -> str:
    """Minimal, deterministic English suffix normalizer used when nltk is absent."""
    if len(word) <= 3 or any(ch.isdigit() for ch in word):
        return word
    w = word
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("sses") and len(w) > 5:
        w = w[:-2]
    elif w.endswith(("ches", "shes", "xes", "zes")) and len(w) > 5:
        w = w[:-2]
    elif w.endswith("s") and len(w) > 3 and not w.endswith(("ss", "us", "is")):
        w = w[:-1]

    if w.endswith("ational") and len(w) > 8:
        w = w[:-5] + "e"
    elif w.endswith("ization") and len(w) > 8:
        w = w[:-5] + "e"
    elif w.endswith("tional") and len(w) > 7:
        w = w[:-2]
    elif w.endswith("ied") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("ing") and len(w) > 5 and _VOWEL_RE.search(w[:-3]):
        stem = w[:-3]
        if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
            stem = stem[:-1]
        w = stem
    elif w.endswith("ed") and len(w) > 4 and _VOWEL_RE.search(w[:-2]):
        stem = w[:-2]
        if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
            stem = stem[:-1]
        w = stem

    if w.endswith("ly") and len(w) > 5 and _VOWEL_RE.search(w[:-2]):
        w = w[:-2]
    elif w.endswith(("ment", "ness")) and len(w) > 6 and _VOWEL_RE.search(w[:-4]):
        w = w[:-4]
    return w


def stem_token(token: str) -> str:
    if _STEMMER is not None:
        return _STEMMER.stem(token)
    return _stdlib_stem(token)


def normalize_answer(text: Any) -> str:
    raw = "" if text is None else str(text)
    norm = unicodedata.normalize("NFKC", raw).lower()
    norm = "".join(ch for ch in norm if ch not in _PUNCT_CHARS)
    norm = _ARTICLES_RE.sub(" ", norm)
    return " ".join(norm.split())


def _pair_token_f1_em(pred: str, gold: str) -> tuple[float, float]:
    norm_pred = normalize_answer(pred)
    norm_gold = normalize_answer(gold)
    em = 1.0 if norm_pred == norm_gold else 0.0
    p_toks = [stem_token(t) for t in norm_pred.split()]
    g_toks = [stem_token(t) for t in norm_gold.split()]
    if not p_toks or not g_toks:
        return (1.0 if p_toks == g_toks else 0.0), em
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0, em
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    return (2.0 * prec * rec) / (prec + rec), em


def score_token_f1_em(pred: Any, gold: Any, category: int) -> dict[str, float]:
    """Official LoCoMo Token-F1 and Exact Match scorer (with Cat 1 comma-split max-match)."""
    pred_s = "" if pred is None else str(pred)
    gold_s = "" if gold is None else str(gold)
    if int(category) == 1:
        pred_parts = [p.strip() for p in pred_s.split(",") if p.strip()] or [pred_s]
        gold_parts = [g.strip() for g in gold_s.split(",") if g.strip()] or [gold_s]
        per_gold = [max(_pair_token_f1_em(p, g)[0] for p in pred_parts) for g in gold_parts]
        f1 = sum(per_gold) / len(per_gold)
        norm_p_set = {normalize_answer(p) for p in pred_parts}
        norm_g_set = {normalize_answer(g) for g in gold_parts}
        em = 1.0 if (norm_p_set == norm_g_set and len(pred_parts) == len(gold_parts)) else 0.0
        return {"f1": round(f1, 6), "em": round(em, 6)}
    f1, em = _pair_token_f1_em(pred_s, gold_s)
    return {"f1": round(f1, 6), "em": round(em, 6)}


def wilson_ci95(k: int, n: int) -> tuple[float, float]:
    """Exact Wilson score 95% confidence interval for binomial proportion k/n."""
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if n == 0:
        return (0.0, 0.0)
    if k < 0 or k > n:
        raise ValueError(f"k must satisfy 0 <= k <= n, got k={k}, n={n}")
    z = 1.959963984540054
    z2 = z * z
    p = k / n
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    lo = 0.0 if k == 0 else max(0.0, center - half)
    hi = 1.0 if k == n else min(1.0, center + half)
    return (lo, hi)


def validate_external_path(path: Path, repo_root: Path, *, flag_name: str = "path") -> Path:
    """Refuse writing caches or raw predictions inside the tracked git repository."""
    target = Path(path).expanduser().resolve()
    root = Path(repo_root).expanduser().resolve()
    norm_target = Path(os.path.normcase(str(target)))
    norm_root = Path(os.path.normcase(str(root)))
    if norm_target == norm_root or norm_target.is_relative_to(norm_root):
        raise ValueError(
            f"Refusing {flag_name} inside git repository root ({root}): {target}. "
            "Use an external directory such as %TEMP%/dsh-locomo-cache/."
        )
    return target


def redact_secrets(text: str, secret_values: tuple[str, ...] = ()) -> str:
    out = str(text)
    for secret in secret_values:
        if secret and len(secret) >= 8:
            out = out.replace(secret, "[REDACTED]")
    for pat in _SECRET_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out


def assert_no_secrets(payload: Any, *, secret_values: tuple[str, ...] = (), _path: str = "$") -> None:
    """Recursively verify that no API key or sk- token leaks into serialized artifacts."""
    if isinstance(payload, str):
        for secret in secret_values:
            if secret and len(secret) >= 8 and secret in payload:
                raise SecretLeakError(f"Runtime API secret detected in output at {_path}")
        for pat in _SECRET_PATTERNS:
            if pat.search(payload):
                raise SecretLeakError(f"Secret key pattern detected in output at {_path}")
    elif isinstance(payload, dict):
        for k, v in payload.items():
            assert_no_secrets(str(k), secret_values=secret_values, _path=f"{_path}.<key>")
            assert_no_secrets(v, secret_values=secret_values, _path=f"{_path}.{k}")
    elif isinstance(payload, (list, tuple)):
        for idx, item in enumerate(payload):
            assert_no_secrets(item, secret_values=secret_values, _path=f"{_path}[{idx}]")


def model_pricing_usd(model: str) -> tuple[float, float]:
    low = (model or "").strip().lower()
    if low in MODEL_PRICING_USD_PER_1M:
        return MODEL_PRICING_USD_PER_1M[low]
    for prefix, rates in sorted(MODEL_PRICING_USD_PER_1M.items(), key=lambda kv: -len(kv[0])):
        if prefix in low:
            return rates
    return DEFAULT_PRICING_USD_PER_1M


def estimate_run_cost(
    *,
    n_cat1_to_4: int,
    n_cat5: int,
    reader_model: str,
    judge_model: str,
    judge_runs: int,
    n_modes: int = 1,
    avg_reader_prompt_tokens: int = 1100,
    avg_reader_completion_tokens: int = 40,
    avg_judge_prompt_tokens: int = 240,
    avg_judge_completion_tokens: int = 12,
) -> dict[str, Any]:
    """Deterministic zero-network token & USD cost estimator for --dry-run-cost."""
    total_qas = (n_cat1_to_4 + n_cat5) * max(1, n_modes)
    reader_calls = total_qas
    judge_calls = total_qas * judge_runs

    r_in = reader_calls * avg_reader_prompt_tokens
    r_out = reader_calls * avg_reader_completion_tokens
    j_in = judge_calls * avg_judge_prompt_tokens
    j_out = judge_calls * avg_judge_completion_tokens

    r_in_rate, r_out_rate = model_pricing_usd(reader_model)
    j_in_rate, j_out_rate = model_pricing_usd(judge_model)
    reader_usd = (r_in * r_in_rate + r_out * r_out_rate) / 1_000_000.0
    judge_usd = (j_in * j_in_rate + j_out * j_out_rate) / 1_000_000.0
    total_usd = reader_usd + judge_usd

    return {
        "dry_run_cost": True,
        "network_calls": 0,
        "n_modes": max(1, n_modes),
        "n_cat1_to_4": n_cat1_to_4,
        "n_cat5": n_cat5,
        "reader_model": reader_model,
        "judge_model": judge_model,
        "judge_runs": judge_runs,
        "estimated_calls": {"reader": reader_calls, "judge": judge_calls, "total": reader_calls + judge_calls},
        "estimated_tokens": {
            "reader_prompt": r_in,
            "reader_completion": r_out,
            "judge_prompt": j_in,
            "judge_completion": j_out,
            "total": r_in + r_out + j_in + j_out,
        },
        "pricing_usd_per_1m": {
            "reader": {"input": r_in_rate, "output": r_out_rate},
            "judge": {"input": j_in_rate, "output": j_out_rate},
        },
        "estimated_cost_usd": {
            "reader": round(reader_usd, 4),
            "judge": round(judge_usd, 4),
            "total": round(total_usd, 4),
        },
    }


def _parse_epoch(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            num = float(s)
            return num if math.isfinite(num) else None
        except ValueError:
            pass
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            return None
    return None


def format_reader_context(
    items: list[dict[str, Any]],
    *,
    anchor_fn: Callable[[str, Any], str] | None = None,
) -> str:
    """Format retrieved memory items chronologically with optional bitemporal anchoring."""
    if not items:
        return "(No relevant conversation excerpts retrieved.)"

    def _sort_key(pair: tuple[int, dict[str, Any]]) -> tuple[int, float, int]:
        idx, it = pair
        ts = _parse_epoch(it.get("observed_at"))
        if ts is None:
            ts = _parse_epoch(it.get("mtime"))
        if ts is not None:
            return (0, ts, idx)
        return (1, 0.0, idx)

    ordered = [it for _, it in sorted(enumerate(items), key=_sort_key)]
    def _anchor_text(raw: str, ref_val: Any) -> str:
        if anchor_fn is not None and ref_val is not None:
            try:
                return anchor_fn(raw, ref_val)
            except Exception:
                return raw
        return raw

    lines: list[str] = []
    seen_texts: set[str] = set()
    for it in ordered:
        ref = it.get("observed_at") if it.get("observed_at") is not None else it.get("mtime")
        text = str(it.get("text") or "").strip()
        if not text:
            continue
        text = _anchor_text(text, ref)
        sibs = it.get("sibling_context") or []
        prev_sibs = [s for s in sibs if s.get("role") == "prev"]
        after_sibs = [s for s in sibs if s.get("role") != "prev"]

        def _emit_sibs(group: list[dict[str, Any]]) -> None:
            for sib in group:
                raw_s = str(sib.get("text") or "").strip()
                if not raw_s:
                    continue
                sref = sib.get("observed_at") if sib.get("observed_at") is not None else sib.get("mtime") or ref
                stxt = _anchor_text(raw_s, sref)
                if stxt == text or stxt in seen_texts:
                    continue
                seen_texts.add(stxt)
                role = sib.get("role")
                tag = "prev" if role == "prev" else ("next" if role == "next" else "adjacent")
                lines.append(f"  [{tag}] {stxt}")

        _emit_sibs(prev_sibs)
        if text not in seen_texts:
            seen_texts.add(text)
            lines.append(f"- {text}")
        _emit_sibs(after_sibs)
    return "\n".join(lines) if lines else "(No relevant conversation excerpts retrieved.)"


def parse_judge_verdict(raw_text: str) -> int:
    """Extract binary verdict {0, 1} from judge JSON output."""
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and "verdict" in parsed:
            val = parsed["verdict"]
            if isinstance(val, bool):
                return int(val)
            if isinstance(val, (int, float)) and int(val) in (0, 1):
                return int(val)
            if isinstance(val, str) and val.strip() in ("0", "1"):
                return int(val.strip())
    except Exception:
        pass
    m = re.search(r'"verdict"\s*:\s*([01])', cleaned)
    if m:
        return int(m.group(1))
    if cleaned in ("0", "1"):
        return int(cleaned)
    raise ValueError(f"Unparseable judge verdict: {cleaned[:120]!r}")


class OpenAICompatClient:
    """Minimal stdlib urllib.request client with JSONL caching and hard USD cost cap."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key_env: str,
        cache_path: Path,
        repo_root: Path,
        max_cost_usd: float = 10.0,
        timeout_s: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self._api_key = os.environ.get(api_key_env, "").strip()
        self.max_cost_usd = float(max_cost_usd)
        self.timeout_s = float(timeout_s)
        self.max_retries = max(1, int(max_retries))
        self.cache_path = validate_external_path(cache_path, repo_root, flag_name="--qa-cache")
        self._cache: dict[str, dict[str, Any]] = {}
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.api_calls = 0
        self.cache_hits = 0
        self.estimated_cost_usd = 0.0
        self._load_cache()

    @property
    def secret_values(self) -> tuple[str, ...]:
        return (self._api_key,) if self._api_key else ()

    def _load_cache(self) -> None:
        if not self.cache_path.is_file():
            return
        with self.cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if isinstance(rec, dict) and isinstance(rec.get("key"), str):
                        self._cache[rec["key"]] = rec
                except Exception:
                    continue

    def _append_cache(self, rec: dict[str, Any]) -> None:
        assert_no_secrets(rec, secret_values=self.secret_values)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")

    def _account_cost(self, model: str, prompt_toks: int, comp_toks: int) -> float:
        in_rate, out_rate = model_pricing_usd(model)
        return (prompt_toks * in_rate + comp_toks * out_rate) / 1_000_000.0

    def chat_completion(
        self,
        *,
        cache_key_obj: dict[str, Any],
        model: str,
        system_prompt: str,
        user_prompt: str,
        seed: int = 0,
        max_tokens: int = 128,
        json_mode: bool = False,
    ) -> str:
        cache_key = _sha256_text(json.dumps(cache_key_obj, ensure_ascii=False, sort_keys=True))
        cached = self._cache.get(cache_key)
        if cached is not None and isinstance(cached.get("content"), str):
            self.cache_hits += 1
            return cached["content"]

        if not self._api_key:
            raise RuntimeError(
                f"API key environment variable {self.api_key_env!r} is not set. "
                "Export it in your shell or run with --dry-run-cost."
            )

        est_in = max(1, (len(system_prompt) + len(user_prompt)) // 4)
        projected = self.estimated_cost_usd + self._account_cost(model, est_in, max_tokens)
        if self.estimated_cost_usd >= self.max_cost_usd or projected > self.max_cost_usd:
            raise BudgetExceededError(
                f"Hard budget cap reached: spent=${self.estimated_cost_usd:.4f}, "
                f"projected=${projected:.4f}, cap=${self.max_cost_usd:.4f}"
            )

        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": model,
            "temperature": 0,
            "seed": int(seed),
            "max_tokens": int(max_tokens),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
            "User-Agent": "dsh-local-memory-locomo-eval/2.0",
        }

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                choices = raw.get("choices") or []
                content = str((choices[0].get("message") or {}).get("content") or "").strip()
                usage = raw.get("usage") or {}
                p_toks = int(usage.get("prompt_tokens") or est_in)
                c_toks = int(usage.get("completion_tokens") or max(1, len(content) // 4))
                self.prompt_tokens += p_toks
                self.completion_tokens += c_toks
                self.api_calls += 1
                self.estimated_cost_usd += self._account_cost(model, p_toks, c_toks)
                rec = {
                    "key": cache_key,
                    "model": model,
                    "seed": int(seed),
                    "content": content,
                    "prompt_tokens": p_toks,
                    "completion_tokens": c_toks,
                }
                self._cache[cache_key] = rec
                self._append_cache(rec)
                return content
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                safe_msg = redact_secrets(f"HTTP {exc.code}: {err_body}", self.secret_values)
                if exc.code == 400 and json_mode and "response_format" in err_body.lower():
                    payload.pop("response_format", None)
                    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    json_mode = False
                    continue
                last_err = RuntimeError(safe_msg)
                if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                    time.sleep(min(8.0, 1.5 * (2**attempt)))
                    continue
                raise last_err from None
            except Exception as exc:
                last_err = RuntimeError(redact_secrets(str(exc), self.secret_values))
                if attempt + 1 < self.max_retries:
                    time.sleep(min(8.0, 1.5 * (2**attempt)))
                    continue
                raise last_err from None
        raise last_err or RuntimeError("chat_completion failed")

    def usage_summary(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "api_calls": self.api_calls,
            "cache_hits": self.cache_hits,
            "estimated_cost_usd": round(self.estimated_cost_usd, 4),
            "max_cost_usd": round(self.max_cost_usd, 4),
        }


class LoCoMoQAEvaluator:
    """Runs Reader + Token-F1/EM + multi-run pinned binary Judge with strict Cat 5 isolation."""

    def __init__(
        self,
        *,
        client: OpenAICompatClient,
        reader_model: str = "gpt-4o-mini",
        judge_model: str = "gpt-4o-mini",
        judge_runs: int = 3,
        seed: int = 0,
        anchor_fn: Callable[[str, Any], str] | None = None,
    ) -> None:
        if judge_runs not in (1, 3):
            raise ValueError(f"judge_runs must be 1 or 3, got {judge_runs}")
        self.client = client
        self.reader_model = reader_model
        self.judge_model = judge_model
        self.judge_runs = judge_runs
        self.seed = int(seed)
        self.anchor_fn = anchor_fn

    def answer_question(self, question: str, items: list[dict[str, Any]]) -> str:
        context = format_reader_context(items, anchor_fn=self.anchor_fn)
        user_prompt = (
            f"Conversation Memory Excerpts (chronological):\n{context}\n\n"
            f"Question: {question}\n"
            "Answer concisely:"
        )
        return self.client.chat_completion(
            cache_key_obj={
                "kind": "reader",
                "model": self.reader_model,
                "prompt_sha256": READER_PROMPT_SHA256,
                "seed": self.seed,
                "question": question,
                "context": context,
            },
            model=self.reader_model,
            system_prompt=READER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            seed=self.seed,
            max_tokens=128,
            json_mode=False,
        )

    def _run_judge_votes(
        self,
        *,
        kind: str,
        system_prompt: str,
        prompt_sha256: str,
        user_prompt: str,
        extra_cache_fields: dict[str, Any],
    ) -> dict[str, Any]:
        votes: list[int] = []
        for run_idx in range(self.judge_runs):
            run_seed = self.seed + run_idx
            raw = self.client.chat_completion(
                cache_key_obj={
                    "kind": kind,
                    "model": self.judge_model,
                    "prompt_sha256": prompt_sha256,
                    "seed": run_seed,
                    **extra_cache_fields,
                },
                model=self.judge_model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                seed=run_seed,
                max_tokens=24,
                json_mode=True,
            )
            votes.append(parse_judge_verdict(raw))
        verdict = 1 if sum(votes) > (len(votes) / 2.0) else 0
        return {"verdict": verdict, "votes": votes, "disagreed": len(set(votes)) > 1}

    def judge_answerable(self, question: str, gold: str, pred: str) -> dict[str, Any]:
        user_prompt = (
            f"Question: {question}\n"
            f"Gold Answer: {gold}\n"
            f"Model Answer: {pred}\n"
            'Return JSON {"verdict": 0|1}:'
        )
        return self._run_judge_votes(
            kind="judge_cat1_4",
            system_prompt=JUDGE_SYSTEM_PROMPT_ANSWERABLE,
            prompt_sha256=JUDGE_ANSWERABLE_PROMPT_SHA256,
            user_prompt=user_prompt,
            extra_cache_fields={"question": question, "gold": gold, "pred": pred},
        )

    def judge_adversarial(self, question: str, adversarial_answer: str, pred: str) -> dict[str, Any]:
        user_prompt = (
            f"Question: {question}\n"
            f"False Adversarial Distractor Answer: {adversarial_answer}\n"
            f"Model Answer: {pred}\n"
            'Return JSON {"verdict": 0|1}:'
        )
        return self._run_judge_votes(
            kind="judge_cat5",
            system_prompt=JUDGE_SYSTEM_PROMPT_ADVERSARIAL,
            prompt_sha256=JUDGE_ADVERSARIAL_PROMPT_SHA256,
            user_prompt=user_prompt,
            extra_cache_fields={"question": question, "adversarial_answer": adversarial_answer, "pred": pred},
        )

    def evaluate_answerable(
        self, question: str, gold: Any, category: int, items: list[dict[str, Any]]
    ) -> dict[str, Any]:
        gold_s = "" if gold is None else str(gold)
        pred = self.answer_question(question, items)
        lex = score_token_f1_em(pred, gold_s, category)
        judged = self.judge_answerable(question, gold_s, pred)
        return {
            "prediction": pred,
            "token_f1": lex["f1"],
            "em": lex["em"],
            "judge_verdict": judged["verdict"],
            "judge_votes": judged["votes"],
            "judge_disagreed": judged["disagreed"],
        }

    def evaluate_adversarial(
        self, question: str, adversarial_answer: Any, items: list[dict[str, Any]]
    ) -> dict[str, Any]:
        adv_s = "" if adversarial_answer is None else str(adversarial_answer)
        pred = self.answer_question(question, items)
        judged = self.judge_adversarial(question, adv_s, pred)
        return {
            "prediction": pred,
            "backend_empty": len(items) == 0,
            "judge_verdict": judged["verdict"],
            "judge_votes": judged["votes"],
            "judge_disagreed": judged["disagreed"],
        }


def summarize_qa_answerable(records: list[dict[str, Any]], category_names: dict[int, str]) -> dict[str, Any]:
    """Aggregate Cat 1-4 QA metrics (Token-F1, EM, J-score, Wilson 95% CI, disagreement)."""

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        if not n:
            return {
                "n": 0,
                "token_f1": 0.0,
                "em": 0.0,
                "j_score": 0.0,
                "j_score_k": 0,
                "j_score_ci95": [0.0, 0.0],
                "judge_disagreement_rate": 0.0,
            }
        k = sum(int(r["judge_verdict"]) for r in rows)
        lo, hi = wilson_ci95(k, n)
        dis = sum(1 for r in rows if r.get("judge_disagreed"))
        return {
            "n": n,
            "token_f1": round(sum(float(r["token_f1"]) for r in rows) / n, 4),
            "em": round(sum(float(r["em"]) for r in rows) / n, 4),
            "j_score": round(k / n, 4),
            "j_score_k": k,
            "j_score_ci95": [round(lo, 4), round(hi, 4)],
            "judge_disagreement_rate": round(dis / n, 4),
        }

    overall = _agg(records)
    by_cat = {}
    for cat_id in (1, 2, 3, 4):
        cname = category_names[cat_id]
        by_cat[cname] = _agg([r for r in records if int(r["category"]) == cat_id])
    return {
        "evaluated_qa": overall["n"],
        "token_f1": overall["token_f1"],
        "em": overall["em"],
        "j_score": overall["j_score"],
        "j_score_k": overall["j_score_k"],
        "j_score_ci95": overall["j_score_ci95"],
        "judge_disagreement_rate": overall["judge_disagreement_rate"],
        "by_category": by_cat,
    }


def summarize_qa_adversarial(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate strictly isolated Cat 5 Adversarial abstention metrics."""
    n = len(records)
    if not n:
        return {
            "evaluated_qa": 0,
            "abstention_j_score": 0.0,
            "abstention_j_score_k": 0,
            "abstention_j_score_ci95": [0.0, 0.0],
            "judge_disagreement_rate": 0.0,
            "backend_empty_rate": 0.0,
        }
    k = sum(int(r["judge_verdict"]) for r in records)
    lo, hi = wilson_ci95(k, n)
    dis = sum(1 for r in records if r.get("judge_disagreed"))
    empty = sum(1 for r in records if r.get("backend_empty"))
    return {
        "evaluated_qa": n,
        "abstention_j_score": round(k / n, 4),
        "abstention_j_score_k": k,
        "abstention_j_score_ci95": [round(lo, 4), round(hi, 4)],
        "judge_disagreement_rate": round(dis / n, 4),
        "backend_empty_rate": round(empty / n, 4),
    }
