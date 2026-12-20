"""Macro-F1 over verticals, exact string match.

usage: python src/score.py --gold data/val.csv --pred path/to/val_pred.csv [--errors N]
gold:  CSV with chat_id, vertical, target
pred:  CSV with chat_id, target_price for every chat_id of gold, extra columns are ignored
"""
import argparse
import csv
import sys

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"


def read_csv(path: str) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def score(gold_rows: list[dict[str, str]], pred: dict[str, str]) -> dict[str, dict[str, float]]:
    stats = {v: {"P": 0, "T": 0, "C": 0} for v in VERTICALS}
    for row in gold_rows:
        v = row["vertical"]
        g = row["target"]
        p = pred[row["chat_id"]]
        s = stats.setdefault(v, {"P": 0, "T": 0, "C": 0})
        if p != NONE:
            s["P"] += 1
        if g != NONE:
            s["T"] += 1
        if p != NONE and p == g:
            s["C"] += 1
    for s in stats.values():
        denom = s["P"] + s["T"]
        s["F1"] = 2 * s["C"] / denom if denom else 1.0
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--errors", type=int, default=0, help="print first N mismatches")
    args = ap.parse_args()

    gold_rows = read_csv(args.gold)
    pred_rows = read_csv(args.pred)
    if not pred_rows or "chat_id" not in pred_rows[0] or "target_price" not in pred_rows[0]:
        print("pred must have columns chat_id,target_price", file=sys.stderr)
        return 2
    pred = {r["chat_id"]: r["target_price"] for r in pred_rows}
    missing = [r["chat_id"] for r in gold_rows if r["chat_id"] not in pred]
    if missing:
        print(f"pred is missing {len(missing)} chat_ids, e.g. {missing[:5]}", file=sys.stderr)
        return 2
    empty = [cid for cid, p in pred.items() if p == ""]
    if empty:
        print(f"pred has {len(empty)} empty target_price, e.g. {empty[:5]}", file=sys.stderr)
        return 2

    stats = score(gold_rows, pred)
    macro = sum(stats[v]["F1"] for v in VERTICALS) / len(VERTICALS)
    print(f"{'vertical':<10} {'F1':>7} {'C':>6} {'P':>6} {'T':>6}")
    for v in VERTICALS:
        s = stats[v]
        print(f"{v:<10} {s['F1']:7.4f} {s['C']:6d} {s['P']:6d} {s['T']:6d}")
    print(f"{'macro':<10} {macro:7.4f}")

    if args.errors:
        shown = 0
        for row in gold_rows:
            p = pred[row["chat_id"]]
            if p != row["target"]:
                print(f"{row['chat_id']}\t{row['vertical']}\tgold={row['target']!r}\tpred={p!r}")
                shown += 1
                if shown >= args.errors:
                    break
    return 0


if __name__ == "__main__":
    sys.exit(main())
