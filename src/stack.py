"""TF-IDF models, LightGBM over candidates, F1 grid, relational features."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import NONE  # noqa: E402
from features import context_string  # noqa: E402

CAT_FEATS = ["variant", "nkind", "unit", "lw_id", "rw_id", "vert_id", "last_w", "dot_after", "dot_last"]


def add_context_text(T: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    msgs = dict(zip(df.chat_id, df.msgs))
    T = T.copy()
    T["ctx"] = [context_string(msgs[c], mi, s, e) for c, mi, s, e in zip(T.chat_id, T.mi, T.s, T.e)]
    return T


def fit_lgb(T_fit: pd.DataFrame, feats: list[str], fold: np.ndarray, others: list[pd.DataFrame], params: dict | None = None,
            rounds: int = 2000, seeds: tuple[int, ...] = (0,), verbose: bool = False, trees: int = 0, patience: int = 100):
    """Returns (OOF, [mean predictions for every table of others], mean number of trees).

    trees > 0: fixed number of trees; trees == 0: early stopping on an inner fold, then refit.
    """
    import lightgbm as lgb
    p = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.7, reg_lambda=2.0, verbose=-1, n_jobs=int(os.environ.get("OMP_NUM_THREADS") or os.cpu_count() or 1), deterministic=True, force_col_wise=True)
    p.update(params or {})
    cats = [c for c in CAT_FEATS if c in feats]
    X, y = T_fit[feats], T_fit.label.values
    oof = np.zeros(len(T_fit))
    preds = [np.zeros(len(o)) for o in others]
    ks = sorted(set(fold))
    assert trees > 0 or len(ks) >= 3, "inner early stopping needs at least three folds"
    iters = []
    for seed in seeds:
        p["seed"] = seed
        for i, k in enumerate(ks):
            tr_m, te_m = fold != k, fold == k
            if trees > 0:
                n = trees
            else:
                inner = ks[(i + 1) % len(ks)]
                a_m, b_m = tr_m & (fold != inner), fold == inner
                m0 = lgb.train(p, lgb.Dataset(X[a_m], y[a_m], categorical_feature=cats), rounds,
                               valid_sets=[lgb.Dataset(X[b_m], y[b_m], categorical_feature=cats)],
                               callbacks=[lgb.early_stopping(patience, verbose=False)])
                n = int(m0.best_iteration)
            m = lgb.train(p, lgb.Dataset(X[tr_m], y[tr_m], categorical_feature=cats), n)
            iters.append(n)
            oof[te_m] += m.predict(X[te_m]) / len(seeds)
            for j, o in enumerate(others):
                if len(o):
                    preds[j] += m.predict(o[feats]) / (len(seeds) * len(ks))
    if verbose:
        print("lgb trees", iters)
    return oof, preds, float(np.mean(iters))


def best_per_dialog(T: pd.DataFrame, p: np.ndarray, chat_ids: list[str], agg: str = "max") -> pd.DataFrame:
    """Returns a table chat_id, text, p with the best text of every dialogue."""
    d = pd.DataFrame({"chat_id": T.chat_id.values, "text": T.text.values, "p": p})
    g = d.groupby(["chat_id", "text"], sort=False).p
    if agg == "max":
        a = g.max().reset_index()
    elif agg == "noisy_or":
        a = (1 - g.apply(lambda x: np.prod(1 - x))).reset_index()
    else:
        a = g.sum().clip(upper=1).reset_index()
    a = a.sort_values(["chat_id", "p"], ascending=[True, False])
    top = a.drop_duplicates("chat_id")
    res = pd.DataFrame({"chat_id": chat_ids}).merge(top, on="chat_id", how="left")
    res["text"] = res.text.fillna(NONE)
    res["p"] = res.p.fillna(0.0)
    return res


def topk_per_dialog(T: pd.DataFrame, p: np.ndarray, k: int = 5) -> dict[str, list[tuple[str, float]]]:
    d = pd.DataFrame({"chat_id": T.chat_id.values, "text": T.text.values, "p": p})
    a = d.groupby(["chat_id", "text"], sort=False).p.max().reset_index().sort_values(["chat_id", "p"], ascending=[True, False])
    out: dict[str, list[tuple[str, float]]] = {}
    for c, t, pp in zip(a.chat_id.values, a.text.values, a.p.values):
        lst = out.setdefault(c, [])
        if len(lst) < k:
            lst.append((t, float(pp)))
    return out


def f1_from(best_text, best_p, gold, thr):
    P = T = C = 0
    for t, p, g in zip(best_text, best_p, gold):
        ans = t != NONE and p >= thr
        P += ans
        T += g != NONE
        C += ans and t == g
    return 2 * C / (P + T) if P + T else 1.0


def f1_grid(text: np.ndarray, p: np.ndarray, gold: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """F1 = 2C/(P+T) of the rule p >= t for every t of grid, shape (len(grid),)."""
    ans = text != NONE
    corr = ans & (text == gold)
    T = int((gold != NONE).sum())
    M = (p[:, None] >= grid[None, :]) & ans[:, None]
    P = M.sum(0)
    C = (M & corr[:, None]).sum(0)
    den = P + T
    return np.where(den > 0, 2 * C / np.maximum(den, 1), 1.0)


def apply_thresholds(best: pd.DataFrame, vertical: pd.Series, thr: dict[str, float] | float) -> list[str]:
    res = []
    for t, p, v in zip(best.text.values, best.p.values, vertical.values):
        th = thr[v] if isinstance(thr, dict) else thr
        res.append(t if t != NONE and p >= th else NONE)
    return res


class FoldTextModel:
    """TF-IDF + logistic regression per fold; models[-1] is fitted on all rows."""

    def __init__(self, C: float = 4.0, ngram=(1, 5), max_features: int = 300000):
        self.C, self.ngram, self.max_features = C, ngram, max_features
        self.models = {}

    def _fit_one(self, texts, y):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=self.ngram, min_df=3, sublinear_tf=True, max_features=self.max_features)
        X = vec.fit_transform(texts)
        clf = LogisticRegression(C=self.C, max_iter=300, solver="liblinear")
        clf.fit(X, y)
        return vec, clf

    def fit(self, texts: np.ndarray, y: np.ndarray, fold: np.ndarray):
        for k in sorted(set(fold)):
            m = fold != k
            self.models[int(k)] = self._fit_one(texts[m], y[m])
        self.models[-1] = self._fit_one(texts, y)
        return self

    def predict(self, texts: np.ndarray, fold: np.ndarray | None = None) -> np.ndarray:
        out = np.zeros(len(texts))
        if fold is None:
            fold = np.full(len(texts), -1)
        for k in set(fold.tolist()):
            m = fold == k
            vec, clf = self.models[int(k)]
            out[m] = clf.predict_proba(vec.transform(texts[m]))[:, 1]
        return out


def dialog_doc(msgs) -> str:
    import regex as re
    return " \n ".join(("s: " if m["side"] else "b: ") + re.sub(r"\d", "9", m["text"].lower())[:400] for m in msgs[:30])


def relational_feats(T: pd.DataFrame, score_col: str, prefix: str, margins=(2.0, 5.0)) -> pd.DataFrame:
    """Candidate against the other candidates of its dialogue by score_col.

    dv_best: log10 ratio of the value to the value of the best-scored candidate
    gap: best score minus own score
    higher_m: number of candidates with a higher value and a score within m of the best
    ismax_m: 1 if higher_m == 0
    """
    n = len(T)
    sc = T[score_col].values.astype(np.float64)
    lv = T["lv"].values.astype(np.float64)
    out = {f"{prefix}_dv_best": np.full(n, np.nan, dtype=np.float32), f"{prefix}_gap": np.full(n, np.nan, dtype=np.float32)}
    for m in margins:
        out[f"{prefix}_higher_{m:g}"] = np.full(n, np.nan, dtype=np.float32)
        out[f"{prefix}_ismax_{m:g}"] = np.full(n, np.nan, dtype=np.float32)
    idx_by_chat: dict[str, list[int]] = {}
    for i, c in enumerate(T.chat_id.values):
        idx_by_chat.setdefault(c, []).append(i)
    texts = T.text.values
    for idxs in idx_by_chat.values():
        ii = np.array(idxs)
        s_ = sc[ii]
        ok = ~np.isnan(s_)
        if not ok.any():
            continue
        b = ii[ok][np.argmax(s_[ok])]
        best_sc, best_lv = sc[b], lv[b]
        for i in ii:
            if np.isnan(sc[i]):
                continue
            out[f"{prefix}_gap"][i] = best_sc - sc[i]
            if lv[i] >= 0 and best_lv >= 0:
                out[f"{prefix}_dv_best"][i] = lv[i] - best_lv
            for m in margins:
                pl = ii[ok & (s_ >= best_sc - m)]
                pl = [j for j in pl if lv[j] >= 0 and texts[j] != texts[i]]
                if lv[i] >= 0:
                    hi = sum(1 for j in pl if lv[j] > lv[i] + 1e-9)
                    out[f"{prefix}_higher_{m:g}"][i] = hi
                    out[f"{prefix}_ismax_{m:g}"][i] = float(hi == 0)
    return pd.DataFrame(out)
