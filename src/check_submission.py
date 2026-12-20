"""Format check of answer.csv against test.csv.

usage: python src/check_submission.py --test data/test.csv --answer path/to/answer.csv
"""
import argparse
import collections
import csv
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--answer", required=True)
    args = ap.parse_args()

    errors: list[str] = []
    raw = open(args.answer, "rb").read()
    if raw.startswith(b"\xef\xbb\xbf"):
        errors.append("file starts with UTF-8 BOM")
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError as e:
        errors.append(f"not valid UTF-8: {e}")

    with open(args.answer, encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        rows = list(reader)
    if header != ["chat_id", "target_price"]:
        errors.append(f"header must be exactly chat_id,target_price, got {header}")

    with open(args.test, encoding="utf-8", newline="") as f:
        test_ids = [r["chat_id"] for r in csv.DictReader(f)]
    test_set = set(test_ids)

    bad_width = [i for i, r in enumerate(rows, start=2) if len(r) != 2]
    if bad_width:
        errors.append(f"{len(bad_width)} rows do not have exactly 2 fields, lines {bad_width[:5]}")
    good = [r for r in rows if len(r) == 2]
    ids = [r[0] for r in good]
    dup = [k for k, c in collections.Counter(ids).items() if c > 1]
    if dup:
        errors.append(f"{len(dup)} duplicated chat_ids, e.g. {dup[:5]}")
    extra = set(ids) - test_set
    if extra:
        errors.append(f"{len(extra)} chat_ids not in test, e.g. {sorted(extra)[:5]}")
    missing = test_set - set(ids)
    if missing:
        errors.append(f"{len(missing)} test chat_ids missing, e.g. {sorted(missing)[:5]}")
    empty = [r[0] for r in good if r[1] == ""]
    if empty:
        errors.append(f"{len(empty)} empty target_price, e.g. {empty[:5]}")
    wrong_none = [r[0] for r in good if r[1].strip().upper() == "NONE" and r[1] != "NONE"]
    if wrong_none:
        errors.append(f"{len(wrong_none)} NONE not written exactly as NONE, e.g. {wrong_none[:5]}")
    padded = [r[0] for r in good if r[1] != r[1].strip()]
    if padded:
        errors.append(f"{len(padded)} target_price with leading/trailing spaces, e.g. {padded[:5]}")

    n_price = sum(1 for r in good if r[1] != "NONE")
    print(f"rows={len(rows)} test={len(test_ids)} prices={n_price} NONE={len(good) - n_price}")
    if errors:
        for e in errors:
            print("ERROR:", e)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
