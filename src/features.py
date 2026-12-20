"""Candidate table: one row per candidate span in buyer messages."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pandas as pd
import regex as re

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from candidates import Cand, gen_candidates  # noqa: E402
from common import NONE  # noqa: E402

VAR_ID = {"max": 0, "max_dot": 1, "prefix": 2, "suffix": 3, "neural": 4}
NK_ID = {"int": 0, "grp": 1, "dec": 2, "sgrp": 3, "word": 4, "unitword": 5, "grp?": 6, "bad": 7, "none": 8}
UNIT_ID = {"": 0, "th": 1, "mil": 2, "impl_th": 3}

LEFT_WORDS = [
    "за", "до", "по", "на", "в", "от", "максимум", "макс", "бюджет", "предложить", "предлагаю", "предложу", "могу", "есть",
    "только", "давайте", "давай", "готов", "готова", "готовы", "отдадите", "отдашь", "край", "пределах", "районе", "около",
    "цена", "цену", "цене", "руках", "хотя", "если", "или", "всего", "больше", "меньше", "дам", "даю", "отдам", "куплю",
    "возьму", "заберу", "устроит", "согласен", "согласна", "итого", "стоит", "стоимость", "скидку", "скидка", "скинуть",
    "скинете", "уступите", "уступить", "доплата", "доплатой", "доплату", "доставка", "доставку", "залог", "предоплата",
    "аванс", "взнос", "пробег", "год", "года", "размер", "тел", "номер", "оценка", "торг", "минус", "плюс", "ещё", "еще",
    "оплата", "оплату", "зарплата", "ставка", "ставку", "нужно", "надо", "хочу", "рассчитываю", "вижу", "примерно", "где-то",
]
RIGHT_WORDS = [
    "отдадите", "отдашь", "отдадите?", "договоримся", "договориться", "заберу", "забрал", "забрать", "заберем", "готов",
    "готова", "готовы", "рассмотрите", "рассматриваете", "продадите", "продашь", "уступите", "уступишь", "могу", "можем",
    "предложить", "предлагаю", "наличными", "наличкой", "наличка", "нал", "налом", "сразу", "сегодня", "завтра", "край",
    "максимум", "потолок", "бюджет", "куплю", "возьму", "устроит", "устраивает", "интересно", "возможно", "можно", "если",
    "за", "в", "на", "и", "не", "без", "с", "год", "года", "году", "км", "пробег", "шт", "штук", "штуки", "лет", "мес",
    "месяц", "месяца", "месяцев", "дней", "дня", "день", "час", "часа", "часов", "минут", "мин", "см", "мм", "кг", "гр",
    "л", "м2", "кв", "квадрат", "квадратов", "метров", "метра", "соток", "человек", "чел", "раз", "раза", "числа", "этаж",
    "комнат", "процентов", "скидку", "скидка", "скидки", "доплата", "доплаты", "доплату", "доставка", "торг", "много",
    "дорого", "мало", "это", "будет", "было", "стоит", "сдадите", "снять", "оплата", "вместе", "плюс", "минус", "или",
]
MONTHS = "январ|феврал|март|апрел|мая|май|июн|июл|август|сентябр|октябр|ноябр|декабр"
NEG_UNIT_RE = re.compile(
    r"^\s?(?:год|г\.|г\b|лет|км|шт|штук|мм|см|кг|гр\b|л\b|л\.|м2|м²|кв|сот|час|мин|дн|день|дня|недел|мес|раз|чел|комн|этаж|%|процент|"
    r"числ|гб|gb|тб|мб|дюйм|\"|°|вольт|ватт|квт|л\.с|лс\b|куб|" + MONTHS + r")", re.I)
OFFER_RE = re.compile(
    r"(?i)\bза\b|отда[дшйм]|забер|предл[ао]|договор|уступ|прода[дшйм]|готов|бюджет|максимум|устро|куплю|возьм|рассм[ао]тр|"
    r"\bкрай\b|потолок|налич|\bнал\b|на руках|согласен|согласна|по рукам|\bдам\b|\bдаю\b")
QUESTION_PRICE_RE = re.compile(r"(?i)сколько|какая цена|цена какая|почём|почем|что по цене|стоимость\?|цена\?")
PHONE_RE = re.compile(r"(?:\+7|\b8)[\s\-(]*\d{3}[\s\-)]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}")
TIME_RE = re.compile(r"\b\d{1,2}[:.]\d{2}\b")


def scale_align(vals: list[float], explicit: list[bool]) -> list[float]:
    """Scales bare numbers to explicit prices of the dialogue (x1e3 or x1e6)."""
    ex = [math.log10(v) for v, e in zip(vals, explicit) if e and v == v and v >= 1000]
    if not ex:
        return list(vals)
    anchor = float(np.median(ex))
    out = []
    for v, e in zip(vals, explicit):
        if e or not (v == v) or v <= 0 or v >= 1000:
            out.append(v)
            continue
        best, bd = v, abs(math.log10(v) - anchor)
        for k in (3, 6):
            d = abs(math.log10(v) + k - anchor)
            if d < bd:
                best, bd = v * 10 ** k, d
        out.append(best if bd < 1.0 else v)
    return out


def dialog_candidates(msgs: list[dict]) -> tuple[list[Cand], list[Cand]]:
    buyer, seller = [], []
    for i, m in enumerate(msgs):
        cs = gen_candidates(m["text"], i)
        (seller if m["side"] else buyer).extend(cs)
    return buyer, seller


LAST_WORDS = ["р", "руб", "рублей", "т", "тыс", "тысяч", "к", "тр", "млн", "мил", "м", "₽", "$", "мл", "лям", "тысячи", "миллион", "миллиона", "рубля", "нал"]
LASTW_ID = {w: i for i, w in enumerate(LAST_WORDS)}
LASTW_RE = re.compile(r"([^\W\d_]+|[₽$€])\.?$")


def after_kind(text: str, pos: int) -> int:
    """Text after pos: 1 end of message, 2 comma, 3 lowercase word, 4 uppercase word, 5 digit, 6 other."""
    rest = text[pos:]
    st = rest.strip()
    if not st:
        return 1
    if rest[:1] in ",;":
        return 2
    ch = st[:1]
    if ch.islower():
        return 3
    if ch.isupper():
        return 4
    if ch.isdigit():
        return 5
    return 6


def word_before(text: str, s: int) -> str:
    m = re.search(r"([^\W\d_]+|[%№#:=+\-*/])[\s\"'«(]*$", text[max(0, s - 30):s])
    return m.group(1).lower() if m else ""


def word_after(text: str, e: int) -> str:
    m = re.match(r"[\s\"'»).,!]*([^\W\d_]+\??|[%+\-*/=?])", text[e:e + 30])
    return m.group(1).lower() if m else ""


def build_rows(chat_id: str, vertical: str, msgs: list[dict], target: str | None, extra_spans: list[tuple[int, int, int]] | None = None) -> list[dict]:
    buyer, seller = dialog_candidates(msgs)
    if extra_spans:
        have = {(c.mi, c.s, c.e) for c in buyer}
        for mi, s, e in extra_spans:
            if (mi, s, e) in have or msgs[mi]["side"]:
                continue
            have.add((mi, s, e))
            from candidates import chain_value, tokenize
            toks = [t for t in tokenize(msgs[mi]["text"][s:e]) if t.kind != "sp"]
            val, raw, unit, cur, nkind = chain_value(toks) if toks else (float("nan"), float("nan"), "", 0, "none")
            buyer.append(Cand(mi, s, e, msgs[mi]["text"][s:e], val, raw, unit, cur, nkind, "neural"))
    if not buyer:
        return []
    n_msg = len(msgs)
    buyer_idx = [i for i, m in enumerate(msgs) if not m["side"]]
    b_rank = {mi: k for k, mi in enumerate(buyer_idx)}
    allc = buyer + seller
    explicit = [(c.unit in ("th", "mil")) or (c.value == c.value and c.value >= 1000) for c in allc]
    aligned = scale_align([c.value for c in allc], explicit)
    bal = aligned[:len(buyer)]
    sal = aligned[len(buyer):]
    b_main = [(c, v) for c, v in zip(buyer, bal) if c.variant in ("max", "neural") and v == v and v > 0]
    s_main = [(c, v) for c, v in zip(seller, sal) if c.variant == "max" and v == v and v > 0]
    b_vals = [v for _, v in b_main]
    s_vals = [v for _, v in s_main]
    b_max = max(b_vals) if b_vals else float("nan")
    s_max = max(s_vals) if s_vals else float("nan")
    s_min = min(s_vals) if s_vals else float("nan")
    b_sorted = sorted(set(b_vals), reverse=True)
    n_b_texts = len({c.text for c, _ in b_main})
    first_side = int(msgs[0]["side"])
    tot_chars = sum(len(m["text"]) for m in msgs)
    main_pos = sorted({(c.mi, c.s) for c, _ in b_main})
    max_by_msg: dict[int, list[Cand]] = {}
    for c in buyer:
        if c.variant == "max":
            max_by_msg.setdefault(c.mi, []).append(c)
    rows = []
    for c, v in zip(buyer, bal):
        text = msgs[c.mi]["text"]
        lw, rw = word_before(text, c.s), word_after(text, c.e)
        cover = [m for m in max_by_msg.get(c.mi, []) if m.s < c.e and c.s < m.e]
        if cover:
            mc = max(cover, key=lambda m: min(m.e, c.e) - max(m.s, c.s))
            cut_l, cut_r = c.s - mc.s, mc.e - c.e
        else:
            cut_l, cut_r = -99, -99
        lwm = LASTW_RE.search(c.text)
        last_w = LASTW_ID.get(lwm.group(1).lower(), len(LAST_WORDS)) if lwm else -1
        dot_after = after_kind(text, c.e + 1) if text[c.e:c.e + 1] == "." else 0
        dot_last = after_kind(text, c.e) if c.text.endswith(".") else 0
        left = text[max(0, c.s - 40):c.s]
        right = text[c.e:c.e + 40]
        lch = text[c.s - 1] if c.s > 0 else ""
        rch = text[c.e] if c.e < len(text) else ""
        prev_seller = [(sc, sv) for sc, sv in s_main if sc.mi < c.mi]
        next_seller = [(sc, sv) for sc, sv in s_main if sc.mi > c.mi]
        ps_last = prev_seller[-1][1] if prev_seller else float("nan")
        ns_first = next_seller[0][1] if next_seller else float("nan")
        same_val_buyer = sum(1 for _, bv in b_main if bv == v)
        same_text_buyer = sum(1 for bc, _ in b_main if bc.text == c.text)
        seller_same_before = sum(1 for sc, sv in prev_seller if sv == v or sc.text == c.text)
        seller_same_after = sum(1 for sc, sv in next_seller if sv == v or sc.text == c.text)
        later_b = [bv for bc, bv in b_main if (bc.mi, bc.s) > (c.mi, c.s)]
        earlier_b = [bv for bc, bv in b_main if (bc.mi, bc.s) < (c.mi, c.s)]
        vv = v if v == v and v > 0 else float("nan")
        row = dict(
            chat_id=chat_id, mi=c.mi, s=c.s, e=c.e, text=c.text, vertical=vertical,
            label=int(target is not None and c.text == target) if target is not None else -1,
            variant=VAR_ID[c.variant], nkind=NK_ID.get(c.nkind, 8), unit=UNIT_ID.get(c.unit, 0), cur=c.cur,
            tlen=len(c.text), n_digits=sum(ch.isdigit() for ch in c.text), has_space=int(" " in c.text or "\xa0" in c.text),
            has_dot=int("." in c.text), has_comma=int("," in c.text),
            lv=math.log10(vv) if vv == vv else -1.0, lraw=math.log10(c.raw) if c.raw == c.raw and c.raw > 0 else -1.0,
            scaled=int(vv == vv and c.value == c.value and vv != c.value),
            round3=int(vv == vv and vv >= 1000 and vv % 1000 == 0), round2=int(vv == vv and vv >= 100 and vv % 100 == 0),
            round_small=int(vv == vv and vv < 1000 and vv % 5 == 0), first_digit=int(c.text[0]) if c.text[:1].isdigit() else -1,
            mi_abs=c.mi, mi_rel=c.mi / max(1, n_msg - 1), mi_from_end=n_msg - 1 - c.mi, b_rank=b_rank[c.mi], b_rank_rel=b_rank[c.mi] / max(1, len(buyer_idx) - 1),
            b_from_end=len(buyer_idx) - 1 - b_rank[c.mi], s_rel=c.s / max(1, len(text)), from_end_chars=len(text) - c.e, msg_len=len(text),
            at_start=int(c.s == 0), at_end=int(c.e == len(text)), msg_only=int(text.strip() == c.text),
            l_digit=int(lch.isdigit()), r_digit=int(rch.isdigit()), l_alpha=int(lch.isalpha()), r_alpha=int(rch.isalpha()),
            l_punct=int(lch in "-–—/*+=:№#"), r_punct=int(rch in "-–—/*+=:%"), r_q=int(bool(re.match(r"\s*\?", right))),
            r_neg_unit=int(bool(NEG_UNIT_RE.match(right))), l_range=int(bool(re.search(r"\d\s?[-–—]\s?$", left))),
            r_range=int(bool(re.match(r"\s?[-–—]\s?\d", right))), msg_q=int("?" in text),
            msg_offer=int(bool(OFFER_RE.search(text))), ctx_offer=int(bool(OFFER_RE.search(left + " " + right))),
            msg_price_q=int(bool(QUESTION_PRICE_RE.search(text))), in_phone=int(bool(PHONE_RE.search(text[max(0, c.s - 14):c.e + 14]))),
            in_time=int(bool(TIME_RE.search(text[max(0, c.s - 3):c.e + 3]))),
            is_bmax=int(vv == vv and vv >= b_max), b_val_rank=b_sorted.index(vv) if vv == vv and vv in b_sorted else -1,
            r_bmax=vv / b_max if vv == vv and b_max == b_max and b_max > 0 else -1.0,
            n_later_b=len(later_b), n_earlier_b=len(earlier_b), later_higher=int(any(x > vv for x in later_b)) if vv == vv else -1,
            later_max_r=max(later_b) / vv if later_b and vv == vv else -1.0, earlier_max_r=max(earlier_b) / vv if earlier_b and vv == vv else -1.0,
            is_first_b=int(main_pos[0] == (c.mi, c.s)) if main_pos else 0, is_last_b=int(main_pos[-1] == (c.mi, c.s)) if main_pos else 0,
            same_val_buyer=same_val_buyer, same_text_buyer=same_text_buyer, seller_same_before=seller_same_before,
            seller_same_after=seller_same_after, r_smax=vv / s_max if vv == vv and s_max == s_max else -1.0,
            r_smin=vv / s_min if vv == vv and s_min == s_min else -1.0, r_ps_last=vv / ps_last if vv == vv and ps_last == ps_last else -1.0,
            r_ns_first=vv / ns_first if vv == vv and ns_first == ns_first else -1.0, n_prev_seller=len(prev_seller), n_next_seller=len(next_seller),
            n_b_main=len(b_main), n_b_texts=n_b_texts, n_s_main=len(s_main), n_msg=n_msg, n_buyer_msg=len(buyer_idx), first_side=first_side,
            tot_chars=tot_chars, prev_is_seller=int(c.mi > 0 and msgs[c.mi - 1]["side"]), next_is_seller=int(c.mi + 1 < n_msg and msgs[c.mi + 1]["side"]),
            prev_seller_q=int(c.mi > 0 and msgs[c.mi - 1]["side"] and "?" in msgs[c.mi - 1]["text"]),
            prev_seller_has_num=int(c.mi > 0 and msgs[c.mi - 1]["side"] and bool(re.search(r"\d", msgs[c.mi - 1]["text"]))),
            cut_l=cut_l, cut_r=cut_r, last_w=last_w, dot_after=dot_after, dot_last=dot_last,
            lw=lw, rw=rw,
        )
        rows.append(row)
    return rows


def build_table(df: pd.DataFrame, extra: dict[str, list[tuple[int, int, int]]] | None = None) -> pd.DataFrame:
    rows = []
    has_t = "target" in df.columns
    for r in df.itertuples():
        rows += build_rows(r.chat_id, r.vertical, r.msgs, r.target if has_t else None, (extra or {}).get(r.chat_id))
    t = pd.DataFrame(rows)
    lw_map = {w: i for i, w in enumerate(LEFT_WORDS)}
    rw_map = {w: i for i, w in enumerate(RIGHT_WORDS)}
    t["lw_id"] = t.lw.map(lw_map).fillna(-1).astype(int)
    t["rw_id"] = t.rw.map(rw_map).fillna(-1).astype(int)
    t["vert_id"] = t.vertical.map({"Goods": 0, "Transport": 1, "Realty": 2, "Services": 3}).astype(int)
    return t


BASE_FEATS = [
    "variant", "nkind", "unit", "cur", "tlen", "n_digits", "has_space", "has_dot", "has_comma", "lv", "lraw", "scaled", "round3", "round2",
    "round_small", "first_digit", "mi_abs", "mi_rel", "mi_from_end", "b_rank", "b_rank_rel", "b_from_end", "s_rel", "from_end_chars", "msg_len",
    "at_start", "at_end", "msg_only", "l_digit", "r_digit", "l_alpha", "r_alpha", "l_punct", "r_punct", "r_q", "r_neg_unit", "l_range", "r_range",
    "msg_q", "msg_offer", "ctx_offer", "msg_price_q", "in_phone", "in_time", "is_bmax", "b_val_rank", "r_bmax", "n_later_b", "n_earlier_b",
    "later_higher", "later_max_r", "earlier_max_r", "is_first_b", "is_last_b", "same_val_buyer", "same_text_buyer", "seller_same_before",
    "seller_same_after", "r_smax", "r_smin", "r_ps_last", "r_ns_first", "n_prev_seller", "n_next_seller", "n_b_main", "n_b_texts", "n_s_main",
    "n_msg", "n_buyer_msg", "first_side", "tot_chars", "prev_is_seller", "next_is_seller", "prev_seller_q", "prev_seller_has_num", "lw_id", "rw_id",
    "vert_id", "cut_l", "cut_r", "last_w", "dot_after", "dot_last",
]


def context_string(msgs: list[dict], mi: int, s: int, e: int, left: int = 70, right: int = 50) -> str:
    text = msgs[mi]["text"]
    prev = ""
    if mi > 0:
        prev = ("S: " if msgs[mi - 1]["side"] else "B: ") + msgs[mi - 1]["text"][-60:]
    return (prev + " || " + text[max(0, s - left):s] + " ⟦" + re.sub(r"\d", "9", text[s:e]) + "⟧ " + text[e:e + right]).lower()
