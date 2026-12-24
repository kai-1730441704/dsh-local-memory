"""Qwen3 split-unit counts and a conservative byte-level budget."""
import base64
import json
import unicodedata
from pathlib import Path

_path = Path(__file__).resolve().with_name("qwen-single-han.b64")
if not _path.is_file():  # In tooling the data lives two levels above shared/domain.
    _path = _path.parents[2] / "contracts" / _path.name
_bits = base64.b64decode(_path.read_bytes().strip(), validate=True)
if len(_bits) != (0xA000 - 0x4E00) // 8:
    raise ValueError("Invalid Qwen3 Han bitmap")
_rules = json.loads(_path.with_name("policy.json").read_text(encoding="utf-8"))["qwen"]
_single = frozenset(_rules["singleTokenNumbers"] + _rules["singleTokenPunctuation"])


def _count_units(text, conservative):
    total = 0
    for ch in unicodedata.normalize("NFC", str(text if text is not None else "")):
        cp = ord(ch)
        i = cp - 0x4E00
        if cp < 128 or ch in _single:
            total += 1
        elif 0 <= i < 0x5200:
            total += 1 if _bits[i >> 3] & (1 << (i & 7)) else 3
        elif not conservative and unicodedata.category(ch).startswith("N"):
            total += 1
        else:
            total += len(ch.encode("utf-8", errors="surrogatepass"))
    return total


def qwen_unit_count(text):
    """Count every numeric character as one pre-tokenizer unit."""
    return _count_units(text, False)


def est_qwen_tokens_upper(text):
    """Reserve UTF-8 bytes when one unit may require multiple tokens."""
    return _count_units(text, True)


estimate_qwen_tokens_upper = est_qwen_tokens_upper
