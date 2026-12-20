#!/usr/bin/env bash
# usage: ./run_cpu.sh
#        GROUP_LLM=q4b:12,34,0 ./run_cpu.sh    another set of large LLMs
# in:    data/{train,val,test}.csv, preds/
# out:   outputs/answer.csv
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$(nproc)}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS MKL_NUM_THREADS=$OMP_NUM_THREADS
# numpy without AVX-512: same result on Intel and AMD
export NPY_DISABLE_CPU_FEATURES=${NPY_DISABLE_CPU_FEATURES-"X86_V4 AVX512_ICL AVX512_SPR"}
PY=${PY:-python}
GROUP_LLM=${GROUP_LLM:-q4b:12,34,0+q14b:12,34,0+avibe:12,34,0+q14b5:tv+avibe5:tv}

for f in train.csv val.csv test.csv; do
  [ -f "data/$f" ] || { echo "data/$f is missing: put the files of the competition into data/"; exit 1; }
done
[ -f data/folds.csv ] || $PY src/make_folds.py --train data/train.csv --val data/val.csv --out data/folds.csv
$PY src/build_stack.py --group_llm "$GROUP_LLM" --tag final | { grep --line-buffered -v "Met negative value in categorical features" || true; }
$PY src/make_answer.py --tag final
sha256sum outputs/answer.csv
