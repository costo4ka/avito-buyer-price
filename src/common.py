"""Paths, data loading, metric, file formats."""
import csv
import functools
import gzip
import hashlib
import json
import os
import pickle

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs")
PREDS = os.path.join(ROOT, "preds")
WORK = os.path.join(ROOT, "work")
VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"


def load(name: str) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(DATA, f"{name}.csv"), dtype=str, keep_default_na=False)
    df["msgs"] = df.payload.map(json.loads)
    return df


def load_folds() -> dict[str, int]:
    fo = pd.read_csv(os.path.join(DATA, "folds.csv"), dtype=str, keep_default_na=False)
    return dict(zip(fo.chat_id, fo.fold.astype(int)))


def read_pickle(path: str):
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


def write_pickle(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wb", compresslevel=6) as f:
        pickle.dump(obj, f, protocol=4)


@functools.lru_cache(maxsize=1)
def dialogue_rows() -> tuple[str, dict[str, int], dict[int, str]]:
    """Rows of train, val, test in this order. Returns (sha1 of the chat_id column, {chat_id: first row}, {first row: chat_id})."""
    ids: list[str] = []
    for n in ("train", "val", "test"):
        ids += pd.read_csv(os.path.join(DATA, f"{n}.csv"), dtype=str, keep_default_na=False, usecols=["chat_id"]).chat_id.tolist()
    row: dict[str, int] = {}
    for i, c in enumerate(ids):
        row.setdefault(c, i)
    return hashlib.sha1("\n".join(ids).encode()).hexdigest(), row, {i: c for c, i in row.items()}


def read_preds(path: str) -> dict[str, dict]:
    """File {"rows": sha1, "sets": {set: {first row: prediction}}}. Returns {set: {chat_id: prediction}}."""
    sha, _, chat_id = dialogue_rows()
    d = read_pickle(path)
    assert d["rows"] == sha, f"{path}: made for another content or order of data/*.csv"
    return {k: {chat_id[i]: p for i, p in v.items()} for k, v in d["sets"].items()}


def write_preds(path: str, sets: dict[str, dict]) -> None:
    """sets: {set: {chat_id: prediction}}."""
    sha, row, _ = dialogue_rows()
    write_pickle(path, {"rows": sha, "sets": {k: {row[c]: p for c, p in v.items()} for k, v in sets.items()}})


def f1_counts(gold: list[str], pred: list[str]) -> tuple[int, int, int]:
    P = sum(p != NONE for p in pred)
    T = sum(g != NONE for g in gold)
    C = sum(p != NONE and p == g for g, p in zip(gold, pred))
    return P, T, C


def macro_f1(df: pd.DataFrame, pred: list[str], verbose: bool = False) -> tuple[float, dict[str, float]]:
    res = {}
    pred = list(pred)
    for v in VERTICALS:
        idx = [i for i, x in enumerate(df.vertical.values) if x == v]
        P, T, C = f1_counts([df.target.values[i] for i in idx], [pred[i] for i in idx])
        res[v] = 2 * C / (P + T) if P + T else 1.0
        if verbose:
            print(f"{v:<10} F1={res[v]:.4f} C={C} P={P} T={T}")
    m = sum(res.values()) / len(VERTICALS)
    if verbose:
        print(f"macro      {m:.4f}")
    return m, res


def write_pred(path: str, chat_ids, target_price, candidate=None, p_candidate=None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if candidate is None:
            w.writerow(["chat_id", "target_price"])
            for c, t in zip(chat_ids, target_price):
                w.writerow([c, t])
        else:
            w.writerow(["chat_id", "target_price", "candidate", "p_candidate"])
            for c, t, k, p in zip(chat_ids, target_price, candidate, p_candidate):
                w.writerow([c, t, k, f"{p:.6f}"])
