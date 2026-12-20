"""LLM scores as candidate features, LLM answers as extra candidate spans.

Stored prediction: {chat_id: {cands: {text_key: log P}, gen: text_key, gen_lp: float, gen_spans: [(message, start, end)]}}
"""
from __future__ import annotations

import hashlib
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import NONE  # noqa: E402
from prep import find_all  # noqa: E402


def text_key(text: str) -> str:
    return NONE if text == NONE else hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest()


def pack_predictions(preds: dict, df: pd.DataFrame) -> dict:
    """{chat_id: {cands: {text: log P}, gen: text, gen_lp: float}} to the stored form."""
    msgs_of = dict(zip(df.chat_id, df.msgs))
    out = {}
    for cid, pr in preds.items():
        gen = pr["gen"]
        spans = []
        if gen and gen != NONE:
            for i, m in enumerate(msgs_of[cid]):
                if m["side"]:
                    continue
                for s in find_all(m["text"], gen):
                    spans.append((i, s, s + len(gen)))
        q = dict(cands={text_key(t): lp for t, lp in pr["cands"].items()}, gen=text_key(gen) if gen else "", gen_lp=pr["gen_lp"],
                 gen_spans=spans[:6])
        if pr.get("skipped"):
            q["skipped"] = True
        out[cid] = q
    return out


def llm_extra_spans(df: pd.DataFrame, preds: dict) -> dict[str, list[tuple[int, int, int]]]:
    """Returns {chat_id: [(message, start, end)]} of the LLM answers in buyer messages."""
    out = {}
    for cid in df.chat_id.values:
        pr = preds.get(cid)
        if pr is not None and pr["gen_spans"]:
            out[cid] = [tuple(x) for x in pr["gen_spans"]]
    return out


def llm_feature_frame(T: pd.DataFrame, preds: dict, prefix: str) -> pd.DataFrame:
    n = len(T)
    cols = {k: np.full(n, np.nan, dtype=np.float32) for k in ("lp", "none", "diff", "rank", "pnorm", "is_gen", "gen_lp", "top", "margin", "p")}
    idx_by_chat: dict[str, list[int]] = {}
    for i, c in enumerate(T.chat_id.values):
        idx_by_chat.setdefault(c, []).append(i)
    keys = [text_key(t) for t in T.text.values]
    for cid, idxs in idx_by_chat.items():
        pr = preds.get(cid)
        if pr is None:
            continue
        cands = pr["cands"]
        none = cands.get(NONE, 0.0)
        row_keys = {keys[i] for i in idxs}
        scored = {t: lp for t, lp in cands.items() if t != NONE and t in row_keys}
        order = sorted(scored.values(), reverse=True)
        mx = max([none] + order) if order else none
        z = np.exp(none - mx) + sum(np.exp(v - mx) for v in order)
        for i in idxs:
            cols["none"][i] = none
            cols["gen_lp"][i] = pr.get("gen_lp", np.nan)
            cols["is_gen"][i] = float(keys[i] == pr["gen"])
            cols["top"][i] = order[0] if order else np.nan
            lp = scored.get(keys[i])
            if lp is None:
                continue
            cols["lp"][i] = lp
            cols["p"][i] = np.exp(lp)
            cols["diff"][i] = lp - none
            cols["rank"][i] = order.index(lp)
            cols["pnorm"][i] = float(np.exp(lp - mx) / z)
            others = [v for t, v in scored.items() if t != keys[i]]
            cols["margin"][i] = lp - (max(others) if others else none)
    return pd.DataFrame({f"{prefix}_{k}": v for k, v in cols.items()})
