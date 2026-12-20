"""Price candidates: chains NUM/NUMWORD/UNIT and their boundary variants with char spans and parsed values."""
from __future__ import annotations

import regex as re
from dataclasses import dataclass, field

SPC = " \u00a0\u202f\u2009"

TOK_RE = re.compile(
    r"(?P<num>\d+(?:[.,]\d+)*)"
    r"|(?P<word>[^\W\d_]+)"
    r"|(?P<cur>[₽$€])"
    r"|(?P<sp>[" + SPC + r"]+)"
    r"|(?P<other>.)",
    re.S,
)

THOU = {
    "тысяч", "тысячи", "тысяча", "тысячу", "тысяче", "тыс", "тыщ", "тыщи", "тыща", "тыщу", "тыш", "тыщь",
    "т", "к", "k", "тр", "тсч", "тыч", "тысч", "тис", "тисяч", "тисич", "тым", "ты", "тч", "тиш", "тыр",
    "косарь", "косаря", "косарей", "штук", "штуки", "штука", "штуку", "рт", "тыщей", "тыс.р", "тк", "кр",
}
MILL = {
    "млн", "миллион", "миллиона", "миллионов", "мил", "мл", "лям", "ляма", "лямов", "лимон", "лимона",
    "лимонов", "м", "кк", "милион", "милиона", "милионов", "мильон", "мильона", "лямон", "миль", "л", "млнов",
    "мио", "млон", "милл", "миллионa",
}
CURW = {
    "рублей", "рубля", "рубль", "руб", "р", "рэ", "рубле", "рублях", "рубли", "рублями", "ру", "руб.",
    "евро", "доллар", "доллара", "долларов", "usd", "eur", "дирхам", "грн", "тенге", "сом", "бакс", "баксов",
    "лур", "деревянных", "целковых",
}
# numeral word: value
NW_UNITS = {
    "ноль": 0, "один": 1, "одна": 1, "одну": 1, "одного": 1, "два": 2, "две": 2, "двух": 2, "три": 3, "трех": 3,
    "трёх": 3, "четыре": 4, "четырех": 4, "четырёх": 4, "пять": 5, "пяти": 5, "шесть": 6, "шести": 6, "семь": 7,
    "семи": 7, "восемь": 8, "восьми": 8, "девять": 9, "девяти": 9, "десять": 10, "десяти": 10,
    "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13, "четырнадцать": 14, "пятнадцать": 15,
    "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19,
    "двадцать": 20, "двадцати": 20, "тридцать": 30, "тридцати": 30, "сорок": 40, "сорока": 40,
    "пятьдесят": 50, "пятидесяти": 50, "пятьсят": 50, "писят": 50, "шестьдесят": 60, "шестидесяти": 60,
    "семьдесят": 70, "семидесяти": 70, "восемьдесят": 80, "восьмидесяти": 80, "девяносто": 90, "девяноста": 90,
    "сто": 100, "ста": 100, "двести": 200, "двухсот": 200, "триста": 300, "трехсот": 300, "трёхсот": 300,
    "четыреста": 400, "четырехсот": 400, "четырёхсот": 400, "пятьсот": 500, "пятисот": 500, "шестьсот": 600,
    "шестисот": 600, "семьсот": 700, "семисот": 700, "восемьсот": 800, "восьмисот": 800, "девятьсот": 900,
    "девятисот": 900, "полтора": 1.5, "полторы": 1.5, "полутора": 1.5, "пол": 0.5, "половину": 0.5,
    "двестиписят": 250, "полтинник": 50, "полтос": 50, "сотку": 100, "сотка": 100, "сотки": 100, "сотню": 100,
    "сотня": 100, "сотни": 100, "сотен": 100, "сот": 100, "десятку": 10, "десятка": 10, "пятёрку": 5,
    "пятерку": 5, "пятерка": 5, "пятёрка": 5, "единичку": 1, "двушку": 2, "трешку": 3, "трёшку": 3,
    "четвертак": 25, "стольник": 100, "пятихатку": 500, "пятихатка": 500, "двадцатку": 20, "тридцатку": 30,
    "полмиллиона": 500000, "полляма": 500000, "поллимона": 500000, "пару": 2, "пара": 2,
}
NUMWORDS = set(NW_UNITS)
UNITW = THOU | MILL | CURW
ABBR_DOT = {"т", "р", "тыс", "руб", "млн", "мил", "мл", "м", "тр", "к", "л"}


@dataclass
class Tok:
    kind: str
    s: int
    e: int
    text: str
    low: str = ""


@dataclass
class Cand:
    mi: int
    s: int
    e: int
    text: str
    value: float
    raw: float
    unit: str
    cur: int
    nkind: str
    variant: str
    extra: dict = field(default_factory=dict)


MASK_RE = re.compile(r"\\u[0-9a-fA-F]{4}|<[A-Z_]+(?:-#\d+)?>")


def mask_special(text: str) -> str:
    """Masks escaped emoji and placeholders, the length is kept."""
    return MASK_RE.sub(lambda m: "\x00" * len(m.group()), text)


def tokenize(text: str) -> list[Tok]:
    toks = []
    text = mask_special(text)
    for m in TOK_RE.finditer(text):
        k = m.lastgroup
        t = Tok(k, m.start(), m.end(), m.group(), m.group().lower())
        toks.append(t)
    return toks


def parse_num(s: str) -> tuple[float, str]:
    """200.000 / 1,5 / 4.000.000 / 12 to (value, kind), kind: int, grp, dec, grp?, bad."""
    parts = re.split(r"[.,]", s)
    if len(parts) == 1:
        return float(parts[0]), "int"
    if all(len(p) == 3 for p in parts[1:]) and len(parts[0]) <= 3 and not (len(parts) == 2 and parts[0] == "0"):
        return float("".join(parts)), "grp"
    if len(parts) == 2:
        try:
            return float(parts[0] + "." + parts[1]), "dec"
        except ValueError:
            return float("nan"), "bad"
    try:
        return float("".join(parts)), "grp?"
    except ValueError:
        return float("nan"), "bad"


def _is_unit(t: Tok) -> bool:
    return (t.kind == "word" and t.low in UNITW) or t.kind == "cur"


def _is_numword(t: Tok) -> bool:
    return t.kind == "word" and t.low in NUMWORDS


def chain_value(toks: list[Tok]) -> tuple[float, float, str, int, str]:
    """Returns (scaled value, raw first number, unit class, has currency, number kind)."""
    total = 0.0
    cur_val = None
    raw = None
    unit = ""
    cur = 0
    nkind = ""
    groups: list[float] = []
    pend_words = 0.0
    have_words = False
    last_mult = None
    for t in toks:
        if t.kind == "num":
            v, k = parse_num(t.text)
            if cur_val is not None and len(t.text) == 3 and t.text.isdigit() and nkind in ("int", "sgrp", "grp", "grp?") and last_mult is None:
                cur_val = cur_val * 1000 + v
                nkind = "sgrp"
            elif cur_val is not None and last_mult is None and re.fullmatch(r"\d{3}(?:[.,]\d{3})+", t.text) and nkind in ("int", "sgrp"):
                cur_val = cur_val * (1000 ** (t.text.count(".") + t.text.count(",") + 1)) + v
                nkind = "sgrp"
            else:
                if cur_val is not None:
                    groups.append(cur_val)
                cur_val = v
                if not nkind:
                    nkind = k
                last_mult = None
            if raw is None:
                raw = cur_val
        elif t.kind == "word" and t.low in NUMWORDS:
            v = NW_UNITS[t.low]
            have_words = True
            if cur_val is None:
                cur_val = float(v)
            elif v == 0.5 or v == 1.5:
                cur_val = cur_val + v if cur_val >= 1 and v == 0.5 else v
            elif last_mult is not None:
                groups.append(cur_val)
                cur_val = float(v)
                last_mult = None
            elif cur_val >= 100 and v < 100 or (cur_val >= 20 and cur_val % 10 == 0 and v < 10):
                cur_val += v
            else:
                # "четыре четыреста", "два пятьсот": thousands + hundreds
                if v >= 100 and cur_val < 100:
                    cur_val = cur_val * 1000 + v
                    unit = unit or "impl_th"
                else:
                    cur_val += v
            if not nkind:
                nkind = "word"
            if raw is None:
                raw = cur_val
        elif t.kind == "word" and t.low in THOU:
            if cur_val is None:
                cur_val = 1.0
                if not nkind:
                    nkind = "unitword"
            if cur_val < 10000 or t.low not in ("т", "тр", "тысяч", "тысячи", "тыс", "к"):
                cur_val *= 1000
            unit = unit or "th"
            last_mult = "th"
        elif t.kind == "word" and t.low in MILL:
            if cur_val is None:
                cur_val = 1.0
                if not nkind:
                    nkind = "unitword"
            if cur_val < 1000:
                cur_val *= 1e6
            unit = "mil" if unit in ("", "th") else unit
            last_mult = "mil"
        elif (t.kind == "word" and t.low in CURW) or t.kind == "cur":
            cur = 1
    if cur_val is not None:
        groups.append(cur_val)
    if not groups:
        return float("nan"), float("nan"), unit, cur, nkind or "none"
    if len(groups) == 1:
        total = groups[0]
    else:
        total = groups[0]
        for g in groups[1:]:
            # "1 млн 200": 1.2e6, "1 млн 200 тыс": already scaled
            if total >= 1e6 and g < 1000:
                total += g * 1000
            elif total >= 1e3 and total < 1e6 and g < 1000:
                total += g
            else:
                total += g
    if raw is None:
        raw = total
    return total, raw, unit, cur, nkind


def find_chains(text: str) -> list[tuple[list[Tok], int, int]]:
    """Returns maximal chains [(tokens, start_char, end_char)]."""
    toks = tokenize(text)
    n = len(toks)
    chains = []
    i = 0
    while i < n:
        t = toks[i]
        starts = False
        if t.kind == "num":
            prev = toks[i - 1] if i > 0 else None
            starts = True
        elif _is_numword(t):
            starts = True
        elif t.kind == "word" and (t.low in MILL or t.low in THOU) and len(t.low) >= 3:
            starts = True
        if not starts:
            i += 1
            continue
        chain = [t]
        j = i + 1
        while j < n:
            # separator: spaces, '.' or none
            k = j
            sep = ""
            if toks[k].kind == "sp" and len(toks[k].text) <= 2:
                sep = "sp"
                k += 1
            elif toks[k].kind == "other" and toks[k].text == "." and k + 1 < n and chain[-1].kind == "word" and chain[-1].low in ABBR_DOT:
                # "т.р", "млн.руб", "тыс. рублей"
                sep = "dot"
                k += 1
                if k < n and toks[k].kind == "sp" and len(toks[k].text) == 1:
                    k += 1
            if k >= n:
                break
            nx = toks[k]
            last = chain[-1]
            ok = False
            if _is_unit(nx):
                # unit after number / numword / unit
                ok = True
                if nx.kind == "word" and nx.low in ("т", "м", "к", "р", "л", "k") and sep == "sp" and last.kind == "word" and last.low not in UNITW:
                    ok = True
            elif nx.kind == "num":
                if last.kind == "num" and sep == "sp" and re.fullmatch(r"\d{3}(?:[.,]\d{3})*", nx.text) and re.fullmatch(r"\d{1,3}(?:[.,]\d{3})*|\d{4}", last.text):
                    ok = True  # 1 000 000 / 3700 000
                elif last.kind == "word" and (last.low in MILL or last.low in THOU or last.low in NUMWORDS) and sep in ("sp", ""):
                    ok = True  # 1 млн 200 / мил 5 / тысяч 10
            elif _is_numword(nx):
                if last.kind == "word" and (last.low in NUMWORDS or last.low in MILL or last.low in THOU) and sep == "sp":
                    ok = True
                elif last.kind == "num" and sep == "sp" and nx.low in ("сот", "сотен", "сотни", "десятка", "десятков"):
                    ok = True
            if not ok:
                break
            chain.append(nx)
            j = k + 1
        if any(c.kind == "num" or _is_numword(c) for c in chain) or (len(chain) == 1 and chain[0].low in MILL | THOU):
            chains.append((chain, chain[0].s, chain[-1].e))
        i = j if j > i + 1 else i + 1
        while i < n and toks[i].s < chains[-1][2] if chains else False:
            i += 1
    return chains


def gen_candidates(text: str, mi: int = 0) -> list[Cand]:
    out: dict[tuple[int, int], Cand] = {}

    def add(toks: list[Tok], variant: str, e_override: int | None = None) -> None:
        s, e = toks[0].s, toks[-1].e if e_override is None else e_override
        if (s, e) in out:
            return
        val, raw, unit, cur, nkind = chain_value(toks)
        out[(s, e)] = Cand(mi, s, e, text[s:e], val, raw, unit, cur, nkind, variant)

    for chain, s, e in find_chains(text):
        add(chain, "max")
        last = chain[-1]
        # "т.р." / "руб." / "тыс."
        if last.kind == "word" and last.low in ABBR_DOT and e < len(text) and text[e] == "." and len(chain) > 1:
            add(chain, "max_dot", e + 1)
        k = len(chain) - 1
        while k > 0:
            sub = chain[:k]
            if sub[-1].kind == "num" or _is_numword(sub[-1]) or _is_unit(sub[-1]):
                add(sub, "prefix")
            k -= 1
        # "500" from "2 500"
        for idx in range(1, len(chain)):
            if chain[idx].kind == "num" or _is_numword(chain[idx]):
                add(chain[idx:], "suffix")
    return sorted(out.values(), key=lambda c: (c.s, c.e))
