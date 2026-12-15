"""Format-preserving date shifting.

All dates belonging to one patient are shifted by the same secret offset, so intervals
(length of stay, days to follow-up) are preserved for analysis while the real dates are not.
"""
from __future__ import annotations

import re
from datetime import date, timedelta

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
_MON = {m.lower(): i + 1 for i, m in enumerate(MONTHS)}
_MON.update({m[:3].lower(): i + 1 for i, m in enumerate(MONTHS)})
_MON["sept"] = 9
MON_RX = r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"


def _month_out(n: int, like: str) -> str:
    full = MONTHS[n - 1]
    out = full if len(like.rstrip(".")) > 4 or like.lower() in ("june", "july") and len(like) == 4 else full[:3]
    if like.isupper():
        return out.upper()
    if like.islower():
        return out.lower()
    return out


def _yy_to_year(yy: int) -> int:
    return 2000 + yy if yy <= 40 else 1900 + yy


def shift_date_string(s: str, offset_days: int) -> str | None:
    """Return `s` shifted by offset_days in the same textual format, or None if unparseable."""
    t = s.strip()
    sh = lambda d: d + timedelta(days=offset_days)  # noqa: E731

    m = re.fullmatch(r"(\d{1,2})([/-])(\d{1,2})\2(\d{4}|\d{2})", t)
    if m:
        mo, sep, dd, yr = m.group(1), m.group(2), m.group(3), m.group(4)
        y = int(yr) if len(yr) == 4 else _yy_to_year(int(yr))
        try:
            d = sh(date(y, int(mo), int(dd)))
        except ValueError:
            return None
        f = lambda v, like: f"{v:02d}" if len(like) == 2 else str(v)  # noqa: E731
        y_out = str(d.year) if len(yr) == 4 else f"{d.year % 100:02d}"
        return f"{f(d.month, mo)}{sep}{f(d.day, dd)}{sep}{y_out}"

    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", t)
    if m:
        try:
            return sh(date(int(m[1]), int(m[2]), int(m[3]))).isoformat()
        except ValueError:
            return None

    m = re.fullmatch(rf"{MON_RX}(\.?)\s+(\d{{1,2}})(st|nd|rd|th)?(,?\s+)?(\d{{4}})?", t, re.I)
    if m:
        mon, dot, dd, suf, sep, yr = m.groups()
        y = int(yr) if yr else 2000
        try:
            d = sh(date(y, _MON[mon.lower()[:3]], int(dd)))
        except (ValueError, KeyError):
            return None
        out = f"{_month_out(d.month, mon)}{dot} {d.day}{_suffix(d.day) if suf else ''}"
        if yr:
            out += f"{sep or ' '}{d.year}"
        return out

    m = re.fullmatch(rf"(\d{{1,2}})(st|nd|rd|th)?(\s+of)?\s+{MON_RX}(\.?)(,?\s+)?(\d{{4}})?", t, re.I)
    if m:
        dd, suf, of, mon, dot, sep, yr = m.groups()
        y = int(yr) if yr else 2000
        try:
            d = sh(date(y, _MON[mon.lower()[:3]], int(dd)))
        except (ValueError, KeyError):
            return None
        out = f"{d.day}{_suffix(d.day) if suf else ''}{of or ''} {_month_out(d.month, mon)}{dot}"
        if yr:
            out += f"{sep or ' '}{d.year}"
        return out

    m = re.fullmatch(rf"{MON_RX}(\.?)\s+(\d{{4}})", t, re.I)
    if m:
        mon, dot, yr = m.groups()
        try:
            d = sh(date(int(yr), _MON[mon.lower()[:3]], 15))
        except (ValueError, OverflowError):
            return None
        return f"{_month_out(d.month, mon)}{dot} {d.year}"

    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})", t)
    if m:
        try:
            d = sh(date(2000, int(m[1]), int(m[2])))
        except ValueError:
            return None
        f = lambda v, like: f"{v:02d}" if len(like) == 2 else str(v)  # noqa: E731
        return f"{f(d.month, m[1])}/{f(d.day, m[2])}"
    return None


def _suffix(n: int) -> str:
    if 11 <= n % 100 <= 13:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
