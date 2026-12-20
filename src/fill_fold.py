"""One fold of a five-fold LLM from the models of the same LLM trained by fold groups.

usage: python src/fill_fold.py q14b5 4 q14b:12,34,0
out:   preds/q14b5/trainval_fold4.pkl.gz
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_stack import load_all, load_group_models  # noqa: E402
from common import PREDS, load, write_preds  # noqa: E402


def main():
    name, fold, spec = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    al, _ = load_all()
    _, lab, tests, _, group_of_fold = load_group_models(spec, al, load("test"))
    r = {"oof": {c: lab[c] for c in al.chat_id[al.fold == fold]}, "test": tests[group_of_fold[fold]]}
    write_preds(os.path.join(PREDS, name, f"trainval_fold{fold}.pkl.gz"), r)
    print(f"{name}: fold {fold} from {spec}, labelled {len(r['oof'])}, test {len(r['test'])}")


if __name__ == "__main__":
    main()
