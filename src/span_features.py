"""Token outputs of the span model as candidate features and n-best candidate spans."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep import Dialog  # noqa: E402

NEG = -1e4


class TokMap:
    """Token and original char mapping of one dialogue."""

    def __init__(self, msgs, vertical, off):
        self.d = Dialog(msgs, vertical)
        self.off = off
        n = len(self.d.text)
        self.c2t = np.full(n + 1, -1, dtype=np.int32)
        for k, (a, b) in enumerate(off):
            self.c2t[a:b] = k
        self.tok_msg = np.array([self.d.c_msg[a] if a < b and a < n else -1 for a, b in off], dtype=np.int32)

    def span_tokens(self, mi, s, e):
        f = self.d.orig_to_full(mi, s, e)
        if f is None:
            return None
        ts, te = int(self.c2t[f[0]]), int(self.c2t[f[1] - 1])
        if ts < 0 or te < 0:
            return None
        return ts, te, int(self.off[ts][0] == f[0]), int(self.off[te][1] == f[1])

    def token_span_orig(self, ts, te):
        a, b = int(self.off[ts][0]), int(self.off[te][1])
        return self.d.full_to_orig(a, b)


def nbest_spans(tm: TokMap, pr: dict, k: int = 4, max_span: int = 24, top_s: int = 6) -> list[tuple[int, int, int, float]]:
    if "nbest" in pr and k <= 3:  # stored with the predictions
        return pr["nbest"][:k]
    ls, le = pr["ls"].astype(np.float32), pr["le"].astype(np.float32)
    n = len(ls)
    if n == 0:
        return []
    cand = []
    for s in np.argsort(-ls, kind="stable")[:top_s]:
        if ls[s] <= NEG / 2:
            continue
        hi = min(n, s + max_span)
        seg = le[s:hi].copy()
        seg[tm.tok_msg[s:hi] != tm.tok_msg[s]] = NEG
        for e in np.argsort(-seg, kind="stable")[:3]:
            if seg[e] <= NEG / 2:
                continue
            cand.append((float(ls[s] + seg[e]), int(s), int(s + e)))
    cand.sort(reverse=True)
    out, seen = [], set()
    for sc, s, e in cand:
        o = tm.token_span_orig(s, e)
        if o is None:
            continue
        mi, a, b = o
        text = tm.d.msgs[mi]["text"]
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a >= b or (mi, a, b) in seen:
            continue
        seen.add((mi, a, b))
        out.append((mi, a, b, sc))
        if len(out) >= k:
            break
    return out


def qa_feature_frame(df: pd.DataFrame, T: pd.DataFrame, preds: dict, offs: dict, prefix: str) -> pd.DataFrame:
    """Returns features for every row of T, same order."""
    msgs = dict(zip(df.chat_id, df.msgs))
    vert = dict(zip(df.chat_id, df.vertical))
    cols = {k: np.full(len(T), np.nan, dtype=np.float32) for k in ("ls", "le", "span", "null", "diff", "cls", "al_s", "al_e", "best", "is_best", "rank", "pnorm", "ls_max", "le_max", "ins")}
    idx_by_chat: dict[str, list[int]] = {}
    for i, c in enumerate(T.chat_id.values):
        idx_by_chat.setdefault(c, []).append(i)
    mi_a, s_a, e_a = T.mi.values, T.s.values, T.e.values
    for cid, idxs in idx_by_chat.items():
        pr = preds.get(cid)
        if pr is None:
            continue
        tm = TokMap(msgs[cid], vert[cid], offs[cid])
        ls, le = pr["ls"].astype(np.float32), pr["le"].astype(np.float32)
        nb = nbest_spans(tm, pr, k=1)
        best_sc = nb[0][3] if nb else NEG
        best_key = nb[0][:3] if nb else None
        spans = []
        for i in idxs:
            st = tm.span_tokens(int(mi_a[i]), int(s_a[i]), int(e_a[i]))
            if st is None:
                spans.append(None)
                continue
            ts, te, a_s, a_e = st
            sc = float(ls[ts] + le[te])
            spans.append(sc)
            cols["ls"][i], cols["le"][i], cols["span"][i] = ls[ts], le[te], sc
            cols["al_s"][i], cols["al_e"][i] = a_s, a_e
            cols["ls_max"][i] = float(ls[ts:te + 1].max())
            cols["le_max"][i] = float(le[ts:te + 1].max())
            # P(start inside the span)
            cols["ins"][i] = float(np.exp(ls[ts + 1:te + 1]).sum()) if te > ts else 0.0
            cols["is_best"][i] = float(best_key == (int(mi_a[i]), int(s_a[i]), int(e_a[i])))
        valid = [s for s in spans if s is not None]
        # softmax over distinct spans and null
        if valid:
            mx = max(max(valid), pr["null"])
            z = np.exp(pr["null"] - mx) + sum(np.exp(s - mx) for s in set(valid))
            order = sorted(set(valid), reverse=True)
        for i, s in zip(idxs, spans):
            cols["null"][i] = pr["null"]
            cols["cls"][i] = pr["cls"]
            cols["best"][i] = best_sc - pr["null"]
            if s is not None:
                cols["diff"][i] = s - pr["null"]
                cols["rank"][i] = order.index(s)
                cols["pnorm"][i] = float(np.exp(s - mx) / z)
    return pd.DataFrame({f"{prefix}_{k}": v for k, v in cols.items()})


def extra_spans(df: pd.DataFrame, preds: dict, offs: dict, k: int = 3) -> dict[str, list[tuple[int, int, int]]]:
    out = {}
    for r in df.itertuples():
        pr = preds.get(r.chat_id)
        if pr is None:
            continue
        tm = TokMap(r.msgs, r.vertical, offs[r.chat_id])
        nb = nbest_spans(tm, pr, k=k)
        out[r.chat_id] = [(mi, a, b) for mi, a, b, sc in nb if sc - pr["null"] > -8 or sc > -6]
    return out
