#!/usr/bin/env python3
"""LoCoMo end-to-end QA evaluator (Token-F1/EM + OpenAI-compatible Reader & Judge).

Implements:
- Official Snap Research LoCoMo Token-F1 & Exact Match (NFKC, lowercase, punctuation &
  {a, an, the, and} stripping, lazy nltk.stem.PorterStemmer primary stemmer with explicit
  --allow-stdlib-stem approximate fallback, Counter F1, and Cat 1 comma-split max-match).
- OpenAI-compatible HTTP client via lazy persistent httpx.Client (keep-alive pooling,
  Retry-After parsing, full-jitter exponential backoff; zero extra deps for --dry-run-cost).
- Shared credential detection & redaction delegated to sandbox_v2.core.security.
- Fixed SHA-256-hashed Reader & binary Judge prompts (separate Cat 1-4 and Cat 5 rubrics).
- Deterministic on-disk JSONL cache, hard USD budget cap, --dry-run-cost estimator,
  Wilson 95% confidence intervals, tracked-repo path refusal, and zero-LLM Cat 5 FP
  4-bucket diagnostics.
"""

from __future__ import annotations

import email.utils
import hashlib
import json
import math
import os
import random
import re
import string
import sys
import time
import unicodedata
from collections import Counter
from datetime import timezone
from pathlib import Path
from typing import Any, Callable

_REPO_ROOT = Path(__file__).resolve().parents[1]
_RUNTIME_ROOT = _REPO_ROOT / "runtime"
if str(_RUNTIME_ROOT) not in sys.path:
    sys.path.insert(0, str(_RUNTIME_ROOT))

from sandbox_v2 import bitemporal, c1
from sandbox_v2.core import security

STEMMER_OFFICIAL = "nltk_porter"
STEMMER_STDLIB_FALLBACK = "stdlib_suffix_normalizer_v1_approx"
_PORTER_CACHE: tuple[type[Any], Any] | None = None

CAT5_FP_BUCKETS = (
    "actor_missing",
    "veto_bypass_high_rr",
    "low_margin_fp",
    "non_actor_premise_swap",
)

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

_MISSING_NLTK_MSG = (
    "Install optional requirements-eval.txt (nltk>=3.9) for official Snap Research "
    "PorterStemmer F1 parity, or pass --allow-stdlib-stem for approximate fallback."
)


class SecretLeakError(ValueError):
    """Raised when an API key or credential pattern is detected in output data."""


class BudgetExceededError(RuntimeError):
    """Raised when estimated LLM API spend would exceed --max-cost-usd."""


def _stdlib_stem(word: str) -> str:
    """Minimal, deterministic English suffix normalizer used only with --allow-stdlib-stem."""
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


def _get_nltk_porter() -> Any:
    global _PORTER_CACHE
    from nltk.stem import PorterStemmer

    if _PORTER_CACHE is not None and _PORTER_CACHE[0] is PorterStemmer:
        return _PORTER_CACHE[1]
    inst = PorterStemmer()
    _PORTER_CACHE = (PorterStemmer, inst)
    return inst


def _resolve_stemmer(*, allow_stdlib_stem: bool = False) -> tuple[Callable[[str], str], str, bool]:
    try:
        stemmer = _get_nltk_porter()
        return stemmer.stem, STEMMER_OFFICIAL, False
    except ImportError as exc:
        if allow_stdlib_stem:
            return _stdlib_stem, STEMMER_STDLIB_FALLBACK, True
        raise RuntimeError(_MISSING_NLTK_MSG) from exc


def get_stemmer_metadata(*, allow_stdlib_stem: bool = False, require: bool = True) -> dict[str, Any]:
    """Return active stemmer metadata, failing fast when required and nltk is absent."""
    if require:
        _, name, non_std = _resolve_stemmer(allow_stdlib_stem=allow_stdlib_stem)
        return {"stemmer": name, "non_standard_stemmer": non_std}
    try:
        _get_nltk_porter()
        return {"stemmer": STEMMER_OFFICIAL, "non_standard_stemmer": False}
    except ImportError:
        if allow_stdlib_stem:
            return {"stemmer": STEMMER_STDLIB_FALLBACK, "non_standard_stemmer": True}
        return {"stemmer": "not_used", "non_standard_stemmer": False}


def stem_token(token: str, *, allow_stdlib_stem: bool = False) -> str:
    stem_fn, _, _ = _resolve_stemmer(allow_stdlib_stem=allow_stdlib_stem)
    return stem_fn(token)


def normalize_answer(text: Any) -> str:
    raw = "" if text is None else str(text)
    norm = unicodedata.normalize("NFKC", raw).lower()
    norm = "".join(ch for ch in norm if ch not in _PUNCT_CHARS)
    norm = _ARTICLES_RE.sub(" ", norm)
    return " ".join(norm.split())


def _pair_token_f1_em(
    pred: str,
    gold: str,
    *,
    stem_fn: Callable[[str], str],
) -> tuple[float, float]:
    norm_pred = normalize_answer(pred)
    norm_gold = normalize_answer(gold)
    em = 1.0 if norm_pred == norm_gold else 0.0
    p_toks = [stem_fn(t) for t in norm_pred.split()]
    g_toks = [stem_fn(t) for t in norm_gold.split()]
    if not p_toks or not g_toks:
        return (1.0 if p_toks == g_toks else 0.0), em
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0, em
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    return (2.0 * prec * rec) / (prec + rec), em


def score_token_f1_em(
    pred: Any,
    gold: Any,
    category: int,
    *,
    allow_stdlib_stem: bool = False,
) -> dict[str, Any]:
    """Official LoCoMo Token-F1 and Exact Match scorer (with Cat 1 comma-split max-match)."""
    stem_fn, stemmer_name, non_std = _resolve_stemmer(allow_stdlib_stem=allow_stdlib_stem)
    pred_s = "" if pred is None else str(pred)
    gold_s = "" if gold is None else str(gold)
    if int(category) == 1:
        pred_parts = [p.strip() for p in pred_s.split(",") if p.strip()] or [pred_s]
        gold_parts = [g.strip() for g in gold_s.split(",") if g.strip()] or [gold_s]
        per_gold = [max(_pair_token_f1_em(p, g, stem_fn=stem_fn)[0] for p in pred_parts) for g in gold_parts]
        f1 = sum(per_gold) / len(per_gold)
        norm_p_set = {normalize_answer(p) for p in pred_parts}
        norm_g_set = {normalize_answer(g) for g in gold_parts}
        em = 1.0 if (norm_p_set == norm_g_set and len(pred_parts) == len(gold_parts)) else 0.0
    else:
        f1, em = _pair_token_f1_em(pred_s, gold_s, stem_fn=stem_fn)
    out: dict[str, Any] = {
        "f1": round(f1, 6),
        "em": round(em, 6),
        "stemmer": stemmer_name,
    }
    if non_std:
        out["non_standard_stemmer"] = True
    return out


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
    """Refuse datasets, snapshots, caches, or raw predictions inside the tracked git repository."""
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


def redact_secrets(text: Any, secret_values: tuple[str, ...] = ()) -> str:
    """Redact runtime API keys and shared credential patterns via sandbox_v2.core.security."""
    if text is None:
        return ""
    if isinstance(text, (dict, list, tuple, set, frozenset)):
        out = security.redact_credential(text, replacement="[REDACTED]")
        for secret in sorted(secret_values, key=len, reverse=True):
            if secret and len(secret) >= 8:
                out = out.replace(secret, "[REDACTED]")
        return out
    out = text.decode("utf-8", errors="replace") if isinstance(text, (bytes, bytearray)) else str(text)
    for secret in sorted(secret_values, key=len, reverse=True):
        if secret and len(secret) >= 8:
            out = out.replace(secret, "[REDACTED]")
    return security.redact_credential(out, replacement="[REDACTED]")


def assert_no_secrets(payload: Any, *, secret_values: tuple[str, ...] = (), _path: str = "$") -> None:
    """Iteratively verify that no API key or credential leaks into serialized artifacts."""
    long_secrets = tuple(s for s in secret_values if s and len(s) >= 8)
    seen: set[int] = set()
    stack: list[tuple[Any, str]] = [(payload, _path)]
    while stack:
        cur, path = stack.pop()
        if isinstance(cur, (bytes, bytearray)):
            cur = cur.decode("utf-8", errors="replace")
        if isinstance(cur, str):
            for secret in long_secrets:
                if secret in cur:
                    raise SecretLeakError(f"Runtime API secret detected in output at {path}")
            if security.contains_secret_token(cur):
                raise SecretLeakError(f"Secret key pattern detected in output at {path}")
        elif isinstance(cur, dict):
            cid = id(cur)
            if cid in seen:
                continue
            seen.add(cid)
            for k, v in cur.items():
                stack.append((v, f"{path}.{k}"))
                stack.append((k, f"{path}.<key>"))
        elif isinstance(cur, (list, tuple, set, frozenset)):
            cid = id(cur)
            if cid in seen:
                continue
            seen.add(cid)
            for idx, item in enumerate(cur):
                stack.append((item, f"{path}[{idx}]"))
    if _path == "$" and isinstance(payload, (dict, list, tuple, set, frozenset)):
        if security.contains_secret_token(payload):
            raise SecretLeakError("Secret key pattern detected in structured output at $")
        try:
            serialized = json.dumps(payload, ensure_ascii=False)
        except (TypeError, ValueError, RecursionError):
            serialized = None
        if serialized is not None:
            for secret in long_secrets:
                if secret in serialized:
                    raise SecretLeakError("Runtime API secret detected in serialized output at $")
            if security.contains_secret_token(serialized):
                raise SecretLeakError("Secret key pattern detected in serialized output at $")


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
    dt = bitemporal.parse_session_date(value)
    return dt.timestamp() if dt is not None else None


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


def parse_retry_after(header_value: str | None, *, now: float | None = None) -> float | None:
    """Parse HTTP Retry-After header (delta-seconds or HTTP-date), clamped to [0.5, 60.0]s."""
    if header_value is None:
        return None
    raw = str(header_value).strip()
    if not raw:
        return None
    try:
        secs = float(raw)
        if math.isfinite(secs):
            return max(0.5, min(60.0, secs))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt is None:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        ref_now = time.time() if now is None else float(now)
        delta = dt.timestamp() - ref_now
        if math.isfinite(delta):
            return max(0.5, min(60.0, delta))
    except (TypeError, ValueError, OverflowError):
        return None
    return None


def _compute_retry_delay(
    attempt: int,
    retry_after: str | None = None,
    *,
    now: float | None = None,
) -> float:
    parsed = parse_retry_after(retry_after, now=now)
    if parsed is not None:
        return parsed
    cap = min(8.0, 1.5 * (2**attempt))
    return random.uniform(0.0, cap)


def classify_cat5_fp_bucket(
    items: list[dict[str, Any]],
    meta: dict[str, Any] | None = None,
) -> str | None:
    """Classify a non-empty Cat 5 adversarial retrieval into 4 mutually exclusive zero-LLM buckets.

    Returns None when items is empty (abstention). Otherwise returns exactly one of:
    - actor_missing: not queried_actors
    - veto_bypass_high_rr: queried_actors and vetoed_count > 0 and best_rr >= 0.72
    - low_margin_fp: remaining queried_actors with best_rr < 0.50 or literal_track rescue
      or (vetoed_count > 0 and veto_gap < 1.0)
    - non_actor_premise_swap: remaining (queried_actors, vetoed_count == 0, best_rr >= 0.50)
    """
    if not items:
        return None

    m = meta if isinstance(meta, dict) else {}
    evidences: list[dict[str, Any]] = []
    for it in items:
        parts = it.get("parts") if isinstance(it.get("parts"), dict) else {}
        ev = parts.get("rr_evidence") if isinstance(parts.get("rr_evidence"), dict) else it.get("rr_evidence")
        if isinstance(ev, dict):
            evidences.append(ev)

    queried_actors: list[str]
    if m.get("queried_actors") is not None:
        queried_actors = [str(a) for a in m["queried_actors"] if str(a).strip()]
    else:
        ev_actors = next((ev.get("queried_actors") for ev in evidences if ev.get("queried_actors") is not None), None)
        if ev_actors is not None:
            queried_actors = [str(a) for a in ev_actors if str(a).strip()]
        elif isinstance(m.get("query"), str) and m["query"].strip():
            queried_actors = c1.queried_actors(m["query"])
        else:
            queried_actors = []

    if not queried_actors:
        return "actor_missing"

    if m.get("vetoed_count") is not None:
        vetoed_count = int(m["vetoed_count"])
    else:
        vc_vals = [int(ev["vetoed_count"]) for ev in evidences if ev.get("vetoed_count") is not None]
        vetoed_count = max(vc_vals) if vc_vals else 0

    if m.get("best_rr") is not None:
        best_rr = float(m["best_rr"])
    else:
        item_rrs: list[float] = []
        for it in items:
            parts = it.get("parts") if isinstance(it.get("parts"), dict) else {}
            rr_val = parts.get("rr") if parts.get("rr") is not None else it.get("rr")
            if isinstance(rr_val, (int, float)) and not isinstance(rr_val, bool) and math.isfinite(rr_val):
                item_rrs.append(float(rr_val))
        if item_rrs:
            best_rr = max(item_rrs)
        else:
            ev_bests = [
                float(ev["best"])
                for ev in evidences
                if isinstance(ev.get("best"), (int, float))
                and not isinstance(ev.get("best"), bool)
                and math.isfinite(ev["best"])
            ]
            best_rr = max(ev_bests) if ev_bests else 0.0

    literal_track = bool(m.get("literal_track")) or any(
        bool((it.get("parts") or {}).get("literal") or it.get("literal_track"))
        for it in items
    )

    if m.get("veto_gap") is not None and isinstance(m["veto_gap"], (int, float)) and math.isfinite(m["veto_gap"]):
        veto_gap: float | None = float(m["veto_gap"])
    else:
        vg_vals = [
            float(ev["veto_gap"])
            for ev in evidences
            if isinstance(ev.get("veto_gap"), (int, float))
            and not isinstance(ev.get("veto_gap"), bool)
            and math.isfinite(ev["veto_gap"])
        ]
        veto_gap = min(vg_vals) if vg_vals else None

    if vetoed_count > 0 and best_rr >= 0.72:
        return "veto_bypass_high_rr"

    if best_rr < 0.50 or literal_track or (vetoed_count > 0 and (veto_gap is None or veto_gap < 1.0)) or vetoed_count > 0:
        return "low_margin_fp"

    return "non_actor_premise_swap"


def aggregate_cat5_fp_breakdown(records: list[Any]) -> dict[str, Any]:
    """Aggregate Cat 5 FP buckets across records so the 4 bucket counts sum exactly to non_empty."""
    counts = {bucket: 0 for bucket in CAT5_FP_BUCKETS}
    total = len(records)
    for rec in records:
        if rec is None:
            continue
        if isinstance(rec, str):
            bucket: str | None = rec
        elif isinstance(rec, dict):
            if "fp_bucket" in rec:
                bucket = rec["fp_bucket"]
            else:
                bucket = classify_cat5_fp_bucket(rec.get("items") or [], rec.get("meta"))
        else:
            continue
        if bucket is None:
            continue
        if bucket not in counts:
            raise ValueError(f"Unknown Cat 5 FP bucket: {bucket!r}")
        counts[bucket] += 1

    non_empty = sum(counts.values())
    return {
        **counts,
        "non_empty": non_empty,
        "total": total,
        "rates": {
            bucket: round(counts[bucket] / non_empty, 4) if non_empty else 0.0
            for bucket in CAT5_FP_BUCKETS
        },
    }


class OpenAICompatClient:
    """Lazy persistent httpx.Client wrapper with JSONL caching, Retry-After, and hard USD cap."""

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
        transport: Any = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self._api_key = os.environ.get(api_key_env, "").strip()
        self.max_cost_usd = float(max_cost_usd)
        self.timeout_s = float(timeout_s)
        self.max_retries = max(1, int(max_retries))
        self._transport = transport
        self._client: Any = None
        self.cache_path = validate_external_path(cache_path, repo_root, flag_name="--qa-cache")
        self._cache: dict[str, dict[str, Any]] = {}
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.api_calls = 0
        self.cache_hits = 0
        self.estimated_cost_usd = 0.0
        self._load_cache()

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                import httpx
            except ImportError as exc:
                raise RuntimeError(
                    "Install optional requirements-eval.txt (httpx>=0.27) for --qa-eval network calls, "
                    "or use --dry-run-cost for zero-dependency offline cost estimation."
                ) from exc
            kwargs: dict[str, Any] = {"timeout": self.timeout_s}
            if self._transport is not None:
                kwargs["transport"] = self._transport
            self._client = httpx.Client(**kwargs)
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> OpenAICompatClient:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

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

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
            "User-Agent": "dsh-local-memory-locomo-eval/3.0",
        }

        client = self._get_client()
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = client.post(url, json=payload, headers=headers)
            except Exception as exc:
                last_err = RuntimeError(redact_secrets(str(exc), self.secret_values))
                if attempt + 1 < self.max_retries:
                    time.sleep(_compute_retry_delay(attempt))
                    continue
                raise last_err from None

            if resp.status_code >= 400:
                raw_body = resp.text or ""
                safe_body = redact_secrets(raw_body, self.secret_values)[:300]
                safe_msg = f"HTTP {resp.status_code}: {safe_body}"
                last_err = RuntimeError(safe_msg)
                if (
                    resp.status_code == 400
                    and json_mode
                    and "response_format" in raw_body.lower()
                    and attempt + 1 < self.max_retries
                ):
                    payload.pop("response_format", None)
                    json_mode = False
                    continue
                if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                    time.sleep(_compute_retry_delay(attempt, resp.headers.get("Retry-After")))
                    continue
                raise last_err

            try:
                raw = resp.json()
            except Exception as exc:
                last_err = RuntimeError(redact_secrets(str(exc), self.secret_values))
                if attempt + 1 < self.max_retries:
                    time.sleep(_compute_retry_delay(attempt))
                    continue
                raise last_err from None

            choices = raw.get("choices") or []
            content = str((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""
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
            self._append_cache(rec)
            self._cache[cache_key] = rec
            return content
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
        allow_stdlib_stem: bool = False,
    ) -> None:
        if judge_runs not in (1, 3):
            raise ValueError(f"judge_runs must be 1 or 3, got {judge_runs}")
        self.allow_stdlib_stem = bool(allow_stdlib_stem)
        self.stemmer_info = get_stemmer_metadata(allow_stdlib_stem=self.allow_stdlib_stem, require=True)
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
        lex = score_token_f1_em(pred, gold_s, category, allow_stdlib_stem=self.allow_stdlib_stem)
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
