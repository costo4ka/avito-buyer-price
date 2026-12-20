"""Final files in outputs/ from one run of build_stack.py, with checks.

usage: python src/make_answer.py --tag final
out:   answer.csv                        chat_id,target_price for test
       test_pred.csv, test_topk.jsonl    answers, best candidate, its probability, top 5 candidates
       oof_pred.csv, oof_topk.jsonl      labelled rows out of fold, train rows then val rows
       val_pred.csv, val_topk.jsonl      val rows of the OOF files
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, NONE, OUT, WORK, load  # noqa: E402

SRC = os.path.dirname(os.path.abspath(__file__))
PRED_COLS = ["chat_id", "target_price", "candidate", "p_candidate"]


def read_rows(path: str) -> tuple[list[str], list[dict]]:
    with open(path, encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames or []), list(r)


def write_rows(path: str, header: list[str], rows) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def read_topk(path: str) -> dict[str, list]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            assert r["chat_id"] not in out, f"{path}: repeated chat_id {r['chat_id']}"
            out[r["chat_id"]] = r["candidates"]
    return out


def write_topk(path: str, ids: list[str], tk: dict[str, list]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for c in ids:
            f.write(json.dumps({"chat_id": c, "candidates": tk[c]}, ensure_ascii=False) + "\n")


def check_pred(fname: str, df) -> dict[str, str]:
    cols, rows = read_rows(os.path.join(OUT, fname))
    assert cols == PRED_COLS, (fname, cols)
    assert [r["chat_id"] for r in rows] == list(df.chat_id), f"{fname}: chat_id order differs from the source file"
    buyer = {c: [m["text"] for m in msgs if not m["side"]] for c, msgs in zip(df.chat_id, df.msgs)}
    n_price = n_cand = 0
    for r in rows:
        t, c, p = r["target_price"], r["candidate"], float(r["p_candidate"])
        assert t and c, f"{fname}: empty value in {r['chat_id']}"
        assert t == t.strip() and c == c.strip(), f"{fname}: surrounding whitespace in {r['chat_id']}"
        assert 0.0 <= p <= 1.0, (fname, r["chat_id"], p)
        assert t in (NONE, c), f"{fname}: answer differs from the candidate in {r['chat_id']}"
        if c == NONE:
            assert p == 0.0 and t == NONE, f"{fname}: no candidate but p={p} in {r['chat_id']}"
        else:
            n_cand += 1
            assert any(c in m for m in buyer[r["chat_id"]]), f"{fname}: candidate is not a verbatim part of a buyer message in {r['chat_id']}"
        n_price += t != NONE
    print(f"{fname}: rows={len(rows)} prices={n_price} with candidate={n_cand}, every candidate is verbatim in a buyer message")
    pred = {}
    for r in rows:
        assert pred.get(r["chat_id"], r["target_price"]) == r["target_price"], f"{fname}: two answers for {r['chat_id']}"
        pred[r["chat_id"]] = r["target_price"]
    return pred


def check_topk(fname: str, ids: list[str], pred: dict[str, str]) -> None:
    seen = []
    n_empty = 0
    with open(os.path.join(OUT, fname), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            cands = r["candidates"]
            assert len(cands) <= 5, (fname, r["chat_id"])
            assert all(isinstance(t, str) and t and isinstance(s, (int, float)) for t, s in cands), (fname, r["chat_id"])
            assert all(cands[i][1] >= cands[i + 1][1] for i in range(len(cands) - 1)), f"{fname}: scores not sorted in {r['chat_id']}"
            assert len({t for t, _ in cands}) == len(cands), f"{fname}: repeated text in {r['chat_id']}"
            seen.append(r["chat_id"])
            n_empty += not cands
            if pred[r["chat_id"]] != NONE:
                assert cands and cands[0][0] == pred[r["chat_id"]], f"{fname}: answer is not the top-1 candidate in {r['chat_id']}"
    assert seen == ids, f"{fname}: chat_id list differs ({len(seen)} lines, expected {len(ids)})"
    print(f"{fname}: lines={len(seen)} without candidates={n_empty}, every answer is the top-1 candidate")


def tool(name: str, *args: str) -> str:
    r = subprocess.run([sys.executable, os.path.join(SRC, name), *args], capture_output=True, text=True)
    assert r.returncode == 0, f"{name} failed: {r.stdout}{r.stderr}"
    return r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="final")
    args = ap.parse_args()
    t = args.tag
    tr, va, te = load("train"), load("val"), load("test")
    tr_ids, va_ids, te_ids = list(dict.fromkeys(tr.chat_id)), list(va.chat_id), list(te.chat_id)

    cols, rows = read_rows(os.path.join(OUT, f"{t}_oof_pred.csv"))
    got = [r["chat_id"] for r in rows]
    keep = set(got)
    partial = len(got) < len(tr) + len(va)
    if partial:
        assert set(va_ids) <= keep, "partial OOF must hold every val row"
        tr = tr[tr.chat_id.isin(keep)].reset_index(drop=True)
        tr_ids = [c for c in tr_ids if c in keep]
    assert cols == PRED_COLS and got == list(tr.chat_id) + va_ids, "OOF file does not hold train rows followed by val rows"
    write_rows(os.path.join(OUT, "oof_pred.csv"), cols, [[r[c] for c in cols] for r in rows])
    write_rows(os.path.join(OUT, "val_pred.csv"), cols, [[r[c] for c in cols] for r in rows[len(tr):]])
    _, rows_t = read_rows(os.path.join(OUT, f"{t}_test_pred.csv"))
    write_rows(os.path.join(OUT, "test_pred.csv"), cols, [[r[c] for c in cols] for r in rows_t])
    write_rows(os.path.join(OUT, "answer.csv"), cols[:2], [[r["chat_id"], r["target_price"]] for r in rows_t])
    tk = read_topk(os.path.join(OUT, f"{t}_oof_topk.jsonl"))
    write_topk(os.path.join(OUT, "oof_topk.jsonl"), tr_ids + va_ids, tk)
    write_topk(os.path.join(OUT, "val_topk.jsonl"), va_ids, tk)
    write_topk(os.path.join(OUT, "test_topk.jsonl"), te_ids, read_topk(os.path.join(OUT, f"{t}_test_topk.jsonl")))

    import pandas as pd
    al = pd.concat([tr, va], ignore_index=True)
    po = check_pred("oof_pred.csv", al)
    pv = check_pred("val_pred.csv", va)
    pe = check_pred("test_pred.csv", te)
    assert all(po[c] == pv[c] for c in va_ids)
    check_topk("oof_topk.jsonl", tr_ids + va_ids, po)
    check_topk("val_topk.jsonl", va_ids, pv)
    check_topk("test_topk.jsonl", te_ids, pe)
    cols_a, rows_a = read_rows(os.path.join(OUT, "answer.csv"))
    assert cols_a == ["chat_id", "target_price"]
    assert [(r["chat_id"], r["target_price"]) for r in rows_a] == [(c, pe[c]) for c in te_ids], "answer.csv differs from test_pred.csv"
    print(f"answer.csv: rows={len(rows_a)} prices={sum(r['target_price'] != NONE for r in rows_a)}, identical to test_pred.csv")
    print("check_submission answer.csv: " + tool("check_submission.py", "--test", os.path.join(DATA, "test.csv"), "--answer", os.path.join(OUT, "answer.csv")).strip().splitlines()[-1])
    gold = os.path.join(WORK, "gold_labelled.csv")
    write_rows(gold, ["chat_id", "vertical", "target"], [[r.chat_id, r.vertical, r.target] for r in al.itertuples()])
    print("out-of-fold score, " + ("the labelled rows covered by the stack" if partial else "every labelled row (train + val)") + ":")
    print(tool("score.py", "--gold", gold, "--pred", os.path.join(OUT, "oof_pred.csv")))
    print("all checks passed")


if __name__ == "__main__":
    main()
