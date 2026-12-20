"""LightGBM over candidate rows, best candidate per dialogue, one global threshold.

usage: python src/build_stack.py --group_llm q4b:12,34,0+q14b5:tv --tag final
in:    data/{train,val,test,folds}.csv, preds/<name>/trainval_fold<k>.pkl.gz, preds/<name>/trainonly_fold<group>.pkl.gz
out:   outputs/<tag>_{oof,test}_pred.csv, outputs/<tag>_{oof,test}_topk.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import logging
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, NONE, OUT, PREDS, VERTICALS, WORK, load, load_folds, macro_f1, read_pickle, read_preds, write_pickle, write_pred  # noqa: E402
from decision import Calibrator, decide, hfold, merge_spans, nested_decisions  # noqa: E402
from features import BASE_FEATS, build_table  # noqa: E402
from llm_features import llm_extra_spans, llm_feature_frame  # noqa: E402
from span_features import extra_spans, qa_feature_frame  # noqa: E402
from stack import FoldTextModel, add_context_text, best_per_dialog, dialog_doc, fit_lgb, relational_feats, topk_per_dialog  # noqa: E402

SRC = os.path.dirname(os.path.abspath(__file__))


def quiet() -> None:
    import lightgbm as lgb
    warnings.filterwarnings("ignore", category=FutureWarning)
    log = logging.getLogger("lightgbm")
    log.setLevel(logging.ERROR)
    lgb.register_logger(log)


def sha1_file(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pred_file(name: str, k: int) -> str:
    return os.path.join(PREDS, name, f"trainval_fold{k}.pkl.gz")


def cache_key(qa_names, llm_names, folds_use) -> str:
    parts = [f"folds={folds_use}"]
    for n in list(qa_names) + list(llm_names):
        for k in folds_use:
            parts.append(f"{n}/{k}:{sha1_file(pred_file(n, k))}")
    for f in ("features.py", "candidates.py", "span_features.py", "llm_features.py", "stack.py", "prep.py"):
        parts.append(f"{f}:{sha1_file(os.path.join(SRC, f))}")
    own = "".join(inspect.getsource(fn) for fn in (build_data, add_text_models, load_fold_models, load_all))
    parts.append("build:" + hashlib.sha1(own.encode()).hexdigest())
    for f in ("train.csv", "val.csv", "test.csv", "folds.csv"):
        parts.append(f"{f}:{sha1_file(os.path.join(DATA, f))}")
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


def load_fold_models(name: str, folds_use: list[int], ids_of_fold: dict[int, set], test_ids: set) -> tuple[dict, list[dict]]:
    """Returns (OOF {chat_id: prediction}, [{"test": {chat_id: prediction}} per fold])."""
    oof: dict = {}
    models = []
    for k in folds_use:
        r = read_preds(pred_file(name, k))
        got = set(r["oof"])
        assert got == ids_of_fold[k], f"{name} fold {k}: OOF ids differ from the fold ({len(got)} vs {len(ids_of_fold[k])})"
        assert set(r["test"]) == test_ids, f"{name} fold {k}: test ids differ"
        assert "val" not in r, f"{name} fold {k}: not a trainval file"
        oof.update(r["oof"])
        models.append({"test": r["test"]})
    return oof, models


def load_all() -> tuple[pd.DataFrame, pd.DataFrame]:
    tr, va, te = load("train"), load("val"), load("test")
    tr["split"], va["split"] = "train", "val"
    al = pd.concat([tr, va], ignore_index=True)
    # train has 10 repeated chat_id
    assert te.chat_id.is_unique and not (set(al.chat_id) & set(te.chat_id))
    folds = load_folds()
    al["fold"] = al.chat_id.map(folds)
    assert al.fold.notna().all()
    al["fold"] = al.fold.astype(int)
    return al, te


def add_text_models(al: pd.DataFrame, st: pd.DataFrame, te: pd.DataFrame, S: pd.DataFrame, E0: pd.DataFrame) -> None:
    """Adds columns tm_ctx and tm_dlg to S (out of fold) and E0 (test). Cache: preds/tfidf/text_models.pkl.gz."""
    h = hashlib.sha1()
    for f in ("train.csv", "val.csv", "test.csv", "folds.csv"):
        h.update(sha1_file(os.path.join(DATA, f)).encode())
    for T in (S, E0):
        for c in ("chat_id", "text", "ctx"):
            h.update("\x00".join(T[c].values).encode("utf-8"))
    key, path = h.hexdigest(), os.path.join(PREDS, "tfidf", "text_models.pkl.gz")
    if os.path.exists(path):
        d = read_pickle(path)
        if d["key"] == key:
            for T, n in ((S, "labelled"), (E0, "test")):
                for c in ("tm_ctx", "tm_dlg"):
                    T[c] = d[n][c]
            print("TF-IDF models: predictions from preds/tfidf")
            return
        print("TF-IDF models: preds/tfidf belongs to other rows, fitted again")
    fold_of = dict(zip(al.chat_id, al.fold))
    T_all = add_context_text(build_table(al), al)
    tm = FoldTextModel().fit(T_all.ctx.values, T_all.label.values, T_all.chat_id.map(fold_of).values)
    S["tm_ctx"] = tm.predict(S.ctx.values, S.chat_id.map(fold_of).values)
    E0["tm_ctx"] = tm.predict(E0.ctx.values)
    dm = FoldTextModel(C=2.0, ngram=(2, 5), max_features=400000).fit(al.msgs.map(dialog_doc).values, (al.target != NONE).astype(int).values, al.fold.values)
    S["tm_dlg"] = S.chat_id.map(dict(zip(st.chat_id, dm.predict(st.msgs.map(dialog_doc).values, st.fold.values)))).values
    E0["tm_dlg"] = E0.chat_id.map(dict(zip(te.chat_id, dm.predict(te.msgs.map(dialog_doc).values)))).values
    write_pickle(path, {"key": key, **{n: {c: T[c].values for c in ("tm_ctx", "tm_dlg")} for T, n in ((S, "labelled"), (E0, "test"))}})


def build_data(qa_names: list[str], llm_names: list[str], folds_use: list[int], use_cache: bool = True) -> dict:
    """Returns dict: st and te (dialogues), S (labelled candidates), E (K tables of test candidates), groups {name: columns}, K."""
    cdir = os.path.join(WORK, "cache")
    os.makedirs(cdir, exist_ok=True)
    cp = os.path.join(cdir, f"tables_{cache_key(qa_names, llm_names, folds_use)}.pkl")
    if use_cache and os.path.exists(cp):
        try:
            with open(cp, "rb") as f:
                d = pickle.load(f)
            print(f"loaded cache {os.path.basename(cp)}")
            return d
        except (ImportError, AttributeError, pickle.UnpicklingError, EOFError) as e:
            print(f"cache {os.path.basename(cp)} is not readable here ({e}), built again")
    t0 = time.time()
    al, te = load_all()
    ids_of_fold = {k: set(al.chat_id[al.fold == k]) for k in sorted(al.fold.unique())}
    test_ids = set(te.chat_id)
    oofs, offs_of, sets = {}, {}, {}
    for n in qa_names:
        oofs[n], sets[n] = load_fold_models(n, folds_use, ids_of_fold, test_ids)
        offs_of[n] = read_preds(os.path.join(PREDS, n, "offsets.pkl.gz"))["offsets"]
        assert set(al.chat_id) | test_ids <= set(offs_of[n]), f"{n}: offsets.pkl.gz does not cover the current data"
        print(f"span model {n}: models={len(sets[n])} oof={len(oofs[n])}")
    for n in llm_names:
        oofs[n], sets[n] = load_fold_models(n, folds_use, ids_of_fold, test_ids)
        print(f"llm {n}: models={len(sets[n])} oof={len(oofs[n])}")
    K = len(folds_use)
    st = al[al.fold.isin(folds_use)].reset_index(drop=True)

    def extras_oof(df):
        return merge_spans(*([extra_spans(df, oofs[n], offs_of[n]) for n in qa_names] + [llm_extra_spans(df, oofs[n]) for n in llm_names]))

    def extras_test(df):
        ds = []
        for n in qa_names:
            ds += [extra_spans(df, m["test"], offs_of[n]) for m in sets[n]]
        for n in llm_names:
            ds += [llm_extra_spans(df, m["test"]) for m in sets[n]]
        return merge_spans(*ds)

    S = add_context_text(build_table(st, extras_oof(st)), st)
    E0 = add_context_text(build_table(te, extras_test(te)), te)
    print(f"tables: stack rows {len(S)} / {len(st)} dialogs, test {len(E0)}, model sets K={K} ({time.time() - t0:.0f}s)")

    add_text_models(al, st, te, S, E0)
    print(f"text models ({time.time() - t0:.0f}s)")

    groups = {"base": list(BASE_FEATS), "text": ["tm_ctx", "tm_dlg"]}

    def add_model_feats(T, df, get_preds):
        for n in qa_names:
            F = qa_feature_frame(df, T, get_preds(n), offs_of[n], n)
            cols = list(F.columns)
            for c in cols:
                T[c] = F[c].values
            R = relational_feats(T, f"{n}_span", f"{n}_rel")
            for c in R.columns:
                T[c] = R[c].values
            cols += list(R.columns)
            groups[n] = cols
        for n in llm_names:
            F = llm_feature_frame(T, get_preds(n), n)
            cols = list(F.columns)
            for c in cols:
                T[c] = F[c].values
            R = relational_feats(T, f"{n}_lp", f"{n}_rel")
            for c in R.columns:
                T[c] = R[c].values
            cols += list(R.columns)
            groups[n] = cols

    add_model_feats(S, st, lambda n: oofs[n])
    E = []
    for k in range(K):
        Ek = E0.copy()
        add_model_feats(Ek, te, lambda n: sets[n][k]["test"])
        E.append(Ek)
    S["fold"] = S.chat_id.map(dict(zip(al.chat_id, al.fold))).values
    d = dict(st=st[["chat_id", "vertical", "target", "fold", "split"]], te=te[["chat_id", "vertical"]], S=S, E=E, groups=groups, K=K)
    with open(cp, "wb") as f:
        pickle.dump(d, f, protocol=4)
    print(f"features ready ({time.time() - t0:.0f}s), cached {os.path.basename(cp)}")
    return d


def load_group_models(spec: str, st: pd.DataFrame, te: pd.DataFrame) -> tuple[str, dict, list[dict], set, dict]:
    """spec: name:12,34,0 (preds/<name>/trainonly_fold<group>.pkl.gz) or name:tv (preds/<name>/trainval_fold<k>.pkl.gz).

    Returns (name, labelled {chat_id: prediction}, [test {chat_id: prediction} per model], covered chat_ids,
    {common fold: index of the model})."""
    name, tags = spec.split(":")
    al, _ = load_all()
    if tags == "tv":
        ks = sorted(int(k) for k in al.fold.unique())
        oof, models = load_fold_models(name, ks, {k: set(al.chat_id[al.fold == k]) for k in ks}, set(te.chat_id))
        return name, oof, [m["test"] for m in models], set(st.chat_id), {k: i for i, k in enumerate(ks)}
    va_ids = set(al.chat_id[al.split == "val"])
    lab, tests, ok = {}, [], set(va_ids)
    files, group_of_fold = [], {}
    for tag in tags.split(","):
        hold = {int(c) for c in tag}
        group_of_fold.update({k: len(files) for k in hold})
        r = read_preds(os.path.join(PREDS, name, f"trainonly_fold{tag}.pkl.gz"))
        tr_ids = set(al.chat_id[(al.split == "train") & al.fold.isin(hold)])
        assert set(r["oof"]) == tr_ids, f"{name}: OOF ids differ from train folds {sorted(hold)}"
        assert set(r["test"]) == set(te.chat_id) and ("val" not in r or set(r["val"]) == va_ids), f"{name}: val or test ids differ"
        assert not (tr_ids & set(lab)), f"{name}: fold groups overlap"
        lab.update(r["oof"])
        ok |= tr_ids
        tests.append(r["test"])
        files.append(r)
    fold_of = dict(zip(al.chat_id, al.fold))
    with_val = [i for i, r in enumerate(files) if "val" in r]
    for c in va_ids:
        g = group_of_fold.get(fold_of[c])
        if g is None or g not in with_val:
            g = with_val[hfold(c, len(with_val))]
        lab[c] = files[g]["val"][c]
    return name, lab, tests, ok & set(st.chat_id), group_of_fold


def report(name: str, st: pd.DataFrame, b_s: pd.DataFrame, sfd: np.ndarray) -> list[str]:
    """Prints nested OOF macro-F1 (all, train, val), returns the predictions."""
    is_val = (st.split == "val").values
    pred = nested_decisions(b_s, st.target, st.vertical, sfd)
    m, r = macro_f1(st, pred)
    parts = {}
    for nm, msk in (("train", ~is_val), ("val", is_val)):
        if msk.any():
            parts[nm] = macro_f1(st[msk].reset_index(drop=True), [x for x, q in zip(pred, msk) if q])[0]
    thr = decide(b_s, st.target, st.vertical, b_s.head(1), st.vertical.head(1))[1]
    print(f"[{name}] nested OOF macro-F1 {m:.4f}  " + " ".join(f"{v} {r[v]:.4f}" for v in VERTICALS)
          + "   " + " ".join(f"{k} {v:.4f}" for k, v in parts.items()) + f"   threshold on all rows: {thr:.2f}", flush=True)
    return pred


def write_all(tag: str, st: pd.DataFrame, te: pd.DataFrame, S: pd.DataFrame, oof: np.ndarray, E: pd.DataFrame, pe: np.ndarray,
              b_s: pd.DataFrame, b_e: pd.DataFrame, oof_pred: list[str], sfd: np.ndarray) -> None:
    cal = Calibrator(b_s, st.target, st.vertical)
    test_pred, thr = decide(b_s, st.target, st.vertical, b_e, te.vertical)
    # p_candidate: isotonic on OOF, cross-fitted by fold for the OOF file
    pc_oof = np.zeros(len(st))
    for f_ in sorted(set(sfd)):
        a, b = sfd != f_, sfd == f_
        c_ = Calibrator(b_s[a].reset_index(drop=True), st.target[a].reset_index(drop=True), st.vertical[a].reset_index(drop=True))
        pc_oof[b] = c_.apply(b_s[b].reset_index(drop=True), st.vertical[b].reset_index(drop=True))[0]
    write_pred(os.path.join(OUT, f"{tag}_oof_pred.csv"), st.chat_id, oof_pred, b_s.text, pc_oof)
    write_pred(os.path.join(OUT, f"{tag}_test_pred.csv"), te.chat_id, test_pred, b_e.text, cal.apply(b_e, te.vertical)[0])
    for nm, T, p, ids in (("test", E, pe, te.chat_id), ("oof", S, oof, st.chat_id)):
        tk = topk_per_dialog(T, p)
        with open(os.path.join(OUT, f"{tag}_{nm}_topk.jsonl"), "w", encoding="utf-8") as f:
            for c in dict.fromkeys(ids):
                f.write(json.dumps({"chat_id": c, "candidates": [[t, round(pp, 6)] for t, pp in tk.get(c, [])]}, ensure_ascii=False) + "\n")
    n_price = sum(x != NONE for x in test_pred)
    print(f"written {tag}: threshold {thr:.2f}; test prices {n_price}/{len(te)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--span", default="rurob_l", help="span model, five fold models")
    ap.add_argument("--llm", default="q17e1", help="LLM with five fold models")
    ap.add_argument("--group_llm", default="q14b:12,34,0", help="LLMs trained by fold groups of train, name:groups, several joined by +")
    ap.add_argument("--folds", default="0,1,2,3,4", help="common folds whose base models are read")
    ap.add_argument("--tag", default="final")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--trees", type=int, default=200, help="fixed number of trees")
    ap.add_argument("--cache", type=int, default=1)
    ap.add_argument("--leaves", type=int, default=31)
    ap.add_argument("--min_child", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.03)
    args = ap.parse_args()
    quiet()
    qa_names = [x for x in args.span.split(",") if x]
    llm_names = [x for x in args.llm.split(",") if x]
    folds_use = [int(x) for x in args.folds.split(",")]
    t0 = time.time()
    D = build_data(qa_names, llm_names, folds_use, bool(args.cache))
    st, te, S, EL, groups, K = D["st"], D["te"], D["S"], D["E"], D["groups"], D["K"]
    params = dict(num_leaves=args.leaves, min_child_samples=args.min_child, learning_rate=args.lr)
    seeds = tuple(range(args.seeds))
    feats = [f for g in groups for f in groups[g]]
    E = EL[0]  # same rows (chat_id, text) in every EL[k]

    loaded = [load_group_models(spec, st, te) for spec in args.group_llm.split("+") if spec]
    ok = set.intersection(*[x[3] for x in loaded]) if loaded else set(st.chat_id)
    m = S.chat_id.isin(ok).values
    S2 = S[m].reset_index(drop=True)
    st2 = st[st.chat_id.isin(ok)].reset_index(drop=True)
    E2 = [Ek.copy() for Ek in EL]
    for nm, lab, tests, _, group_of_fold in loaded:
        S2, E2 = S2.copy(), [Ek.copy() for Ek in E2]  # defragment
        F = llm_feature_frame(S2, lab, nm)
        for c in F.columns:
            S2[c] = F[c].values
        R = relational_feats(S2, f"{nm}_lp", f"{nm}_rel")
        for c in R.columns:
            S2[c] = R[c].values
        feats += list(F.columns) + list(R.columns)
        for k in range(K):
            # E2[k]: models of common fold folds_use[k]
            Fe = llm_feature_frame(E2[k], tests[group_of_fold.get(folds_use[k], k % len(tests))], nm)
            for c in Fe.columns:
                E2[k][c] = Fe[c].values
            Re = relational_feats(E2[k], f"{nm}_lp", f"{nm}_rel")
            for c in Re.columns:
                E2[k][c] = Re[c].values
    full = len(st2) == len(st)
    if full:
        sf2, sfd2 = S2.fold.values, st2.fold.values
    else:
        sf2, sfd2 = S2.chat_id.map(hfold).values, st2.chat_id.map(hfold).values
    print(f"covered {len(st2)} of {len(st)} labelled rows, folds: {'common' if full else 'hash'}")
    oof, pek, it = fit_lgb(S2, feats, sf2, E2, params=params, seeds=seeds, trees=args.trees)
    pe = np.mean(pek, axis=0)
    b_s = best_per_dialog(S2, oof, list(st2.chat_id))
    b_e = best_per_dialog(E, pe, list(te.chat_id))
    print(f"--- stack: feats={len(feats)} rows={len(S2)} dialogs={len(st2)} trees={it:.0f}")
    pred = report(args.tag, st2, b_s, sfd2)
    write_all(args.tag, st2, te, S2, oof, E, pe, b_s, b_e, pred, sfd2)
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
