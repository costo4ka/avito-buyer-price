"""Dialogue text with char alignment to the original messages."""
from __future__ import annotations

import regex as re

PH_MAP = {
    "IMAGE": "<фото>", "VIDEO": "<видео>", "VOICE": "<голосовое>", "FILE": "<файл>", "PERSON_NAME": "<имя>",
    "ADDRESS_HOUSE": "<дом>", "ADDRESS_FLAT": "<квартира>", "URL": "<ссылка>", "PHONE": "<телефон>",
    "ITEM": "<товар>", "GEO": "<гео>", "EMAIL": "<почта>", "LOGIN": "<логин>",
}
NORM_RE = re.compile(
    r"(?P<sur>\\u[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2})"
    r"|(?P<ph><(?P<phname>[A-Z_]+)(?:-#\d+)?>)"
    r"|(?P<ctl>[\x00-\x08\x0b\x0c\x0e-\x1f\u2028\u2029])"
)
VERT_RU = {"Goods": "товары", "Transport": "транспорт", "Realty": "недвижимость", "Services": "услуги"}
BUYER_PREFIX = "покупатель: "
SELLER_PREFIX = "продавец: "


def norm_message(text: str) -> tuple[str, list[int], list[int]]:
    """Returns (normalized text, start and end maps of every char to the original [start, end))."""
    out = []
    os_, oe_ = [], []
    pos = 0
    for m in NORM_RE.finditer(text):
        for i in range(pos, m.start()):
            out.append(text[i])
            os_.append(i)
            oe_.append(i + 1)
        if m.group("sur"):
            g = m.group("sur")
            hi, lo = int(g[2:6], 16), int(g[8:12], 16)
            rep = chr(0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00))
        elif m.group("ph"):
            rep = PH_MAP.get(m.group("phname"), "<данные>")
        else:
            rep = " "
        for ch in rep:
            out.append(ch)
            os_.append(m.start())
            oe_.append(m.end())
        pos = m.end()
    for i in range(pos, len(text)):
        out.append(text[i])
        os_.append(i)
        oe_.append(i + 1)
    return "".join(out), os_, oe_


class Dialog:
    """Full dialogue text; c_msg, c_os, c_oe: message index, original start and end of every char."""

    def __init__(self, msgs: list[dict], vertical: str, buyer_prefix: str = BUYER_PREFIX, seller_prefix: str = SELLER_PREFIX):
        parts = [f"категория: {VERT_RU.get(vertical, vertical)}\n"]
        n0 = len(parts[0])
        self.c_msg = [-1] * n0
        self.c_os = [-1] * n0
        self.c_oe = [-1] * n0
        self.msg_span = []
        self.norm = []
        for i, m in enumerate(msgs):
            pre = seller_prefix if m["side"] else buyer_prefix
            nt, os_, oe_ = norm_message(m["text"])
            self.norm.append((nt, os_, oe_))
            parts.append(pre)
            self.c_msg += [-1] * len(pre)
            self.c_os += [-1] * len(pre)
            self.c_oe += [-1] * len(pre)
            start = len(self.c_msg)
            parts.append(nt)
            self.c_msg += [i] * len(nt)
            self.c_os += os_
            self.c_oe += oe_
            self.msg_span.append((start, start + len(nt)))
            parts.append("\n")
            self.c_msg.append(-1)
            self.c_os.append(-1)
            self.c_oe.append(-1)
        self.text = "".join(parts)
        self.msgs = msgs
        self.buyer = [not m["side"] for m in msgs]
        assert len(self.text) == len(self.c_msg)

    def orig_to_full(self, mi: int, s: int, e: int) -> tuple[int, int] | None:
        """Original span [s, e) of message mi to the full-text span, None if it is not aligned."""
        nt, os_, oe_ = self.norm[mi]
        a = b = None
        for j in range(len(nt)):
            if a is None and os_[j] >= s and oe_[j] > s:
                a = j
            if oe_[j] <= e and os_[j] < e:
                b = j + 1
        if a is None or b is None or b <= a:
            return None
        if os_[a] != s or oe_[b - 1] != e:
            return None
        base = self.msg_span[mi][0]
        return base + a, base + b

    def full_to_orig(self, a: int, b: int) -> tuple[int, int, int] | None:
        """Full-text span [a, b) to (message index, original start, end), None if it crosses messages."""
        if a >= b or a < 0 or b > len(self.c_msg):
            return None
        mi = self.c_msg[a]
        if mi < 0 or self.c_msg[b - 1] != mi:
            return None
        return mi, self.c_os[a], self.c_oe[b - 1]


def find_all(hay: str, needle: str) -> list[int]:
    out = []
    i = hay.find(needle)
    while i >= 0:
        out.append(i)
        i = hay.find(needle, i + 1)
    return out


def gold_spans(msgs: list[dict], target: str, buyer_only: bool = True) -> list[tuple[int, int, int]]:
    """Returns [(message index, start, end)] of target in the messages."""
    if target == "NONE":
        return []
    res = []
    for i, m in enumerate(msgs):
        if buyer_only and m["side"]:
            continue
        for s in find_all(m["text"], target):
            res.append((i, s, s + len(target)))
    if len(res) > 1:
        # not "3000" inside "30000"
        def clean(sp):
            i, s, e = sp
            t = msgs[i]["text"]
            l = t[s - 1] if s > 0 else " "
            r = t[e] if e < len(t) else " "
            return not (l.isdigit() and target[0].isdigit()) and not (r.isdigit() and target[-1].isdigit())
        good = [sp for sp in res if clean(sp)]
        if good:
            res = good
    return res
