"""Deterministic 5-fold split over train+val, stratified by split, vertical and has_price.

usage: python src/make_folds.py --train data/train.csv --val data/val.csv --out data/folds.csv
"""
import argparse
import csv
import hashlib

N_FOLDS = 5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    strata: dict[tuple[str, str, int], list[str]] = {}
    meta: dict[str, tuple[str, str, int]] = {}
    for split, path in (("train", args.train), ("val", args.val)):
        with open(path, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                key = (split, r["vertical"], int(r["target"] != "NONE"))
                strata.setdefault(key, []).append(r["chat_id"])
                meta[r["chat_id"]] = key

    fold: dict[str, int] = {}
    for ids in strata.values():
        ids.sort(key=lambda cid: hashlib.sha1(cid.encode()).hexdigest())
        for i, cid in enumerate(ids):
            fold[cid] = i % N_FOLDS

    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["chat_id", "split", "vertical", "has_price", "fold"])
        for cid, (split, vertical, has_price) in meta.items():
            w.writerow([cid, split, vertical, has_price, fold[cid]])


if __name__ == "__main__":
    main()
