"""Normalized quantities in evidence and in memory conflict checks."""
import re
import unicodedata
from decimal import Decimal

_DIGITS = dict(zip("零〇一二两三四五六七八九", (0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9)))
_SCALE = {"十":10, "百":100, "千":1000, "万":10000}
_MULTI = r"公里|千米|厘米|毫米|公斤|千克|毫克|毫升|万元|星期|小时|分钟|毫秒"
_SINGLE = (r"(?!左右|以上|以下|以内|[的了和与或在是有就都也再还比到至多余])"
           r"[\u3400-\u9fff\U00020000-\U0002FA1F]")
_COMPOUND = r"[大小中整半纸木铁钢铝布皮竹草陶瓷玻塑软硬长短厚薄圆方扁深浅]" + _SINGLE
# A scale is part of the number unless it starts a multi-character unit.
_NUMERAL = r"(?:(?!(?:千米|千克|万元|(?<=[零〇一二两三四五六七八九十百千万])半" + _SINGLE + r"))[零〇一二两三四五六七八九十百千万半])+"
_PAIR = re.compile(r"([-+]?\d+(?:\.\d+)?|" + _NUMERAL + r")\s*("
                   + _MULTI + "|" + _COMPOUND + r"|%|°c|[a-z]+|" + _SINGLE + r")?")


def number(s):
    if s[0] not in _DIGITS and s[0] not in _SCALE and s[0] != "半":
        return Decimal(s)
    total = group = n = 0
    for ch in s:
        if ch in _DIGITS:
            n = n * 10 + _DIGITS[ch]
        elif ch == "半":
            n += Decimal("0.5")
        elif ch == "万":
            total += (group + n or 1) * 10000
            group = n = 0
        else:
            group += (n or 1) * _SCALE[ch]
            n = 0
    return Decimal(total + group + n)


def quantities(text):
    return [(number(a), unit or "") for a, unit in
            _PAIR.findall(unicodedata.normalize("NFKC", text).lower())]
