"""Macro-F1, share of prices and agreement on test of every LLM in preds/, without the stack.

usage: python src/check_models.py
out:   table in stdout, exit code 1 if a model fails the check
"""
import glob
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import NONE, PREDS, load, macro_f1, read_preds  # noqa: E402
from llm_features import text_key  # noqa: E402


def answer(pr: dict) -> str:
    """pr: packed prediction, strings are hashes. Returns the most probable candidate or NONE."""
    best = NONE
    for t, lp in pr["cands"].items():
        if lp > pr["cands"][best] and (t != pr["gen"] or pr["gen_spans"]):
            best = t
    return best


def share(answers) -> float:
    answers = list(answers)
    return sum(a != NONE for a in answers) / len(answers)


def main():
    import pandas as pd
    lab = pd.concat([load("train"), load("val")], ignore_index=True)
    lab = lab.drop_duplicates("chat_id").set_index("chat_id", drop=False)
    rows = []
    for p in sorted(glob.glob(os.path.join(PREDS, "*", "train*_fold*.pkl.gz"))):
        r = read_preds(p)
        if "cands" not in next(iter(r["test"].values())):  # span model
            continue
        d = lab.loc[[c for c in r["oof"]]].copy()
        d["target"] = [text_key(t) for t in d.target]
        rows.append((os.path.relpath(p, PREDS).split(".")[0], d, [answer(r["oof"][c]) for c in d.chat_id], {c: answer(x) for c, x in r["test"].items()}))
    most = {c: Counter(t[c] for *_, t in rows).most_common(1)[0][0] for c in rows[0][3]}
    bad = []
    print(f"{'model':<26}{'dialogues':>10}{'F1':>8}{'prices':>8}{'gold':>7}{'test prices':>13}{'as most models':>16}")
    for name, d, a, t in rows:
        f, gold, test = macro_f1(d, a)[0], share(d.target), share(t.values())
        ok = f > 0.8 and abs(test - gold) < 0.06
        bad += [] if ok else [name]
        print(f"{name:<26}{len(d):>10}{f:>8.4f}{share(a):>8.3f}{gold:>7.3f}{test:>13.3f}{sum(t[c] == most[c] for c in most) / len(most):>16.3f}" + ("" if ok else "   check this model"))
    sys.exit(f"to check: {', '.join(bad)}" if bad else 0)


if __name__ == "__main__":
    main()
