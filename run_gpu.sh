#!/usr/bin/env bash
# usage: ./run_gpu.sh <step>
#   span        ruRoBERTa-large, 5 models, train+val
#   qwen1.7b    Qwen3-1.7B + LoRA, 5 models, train+val
#   qwen4b      Qwen3-4B 4-bit + LoRA, 3 models, train
#   qwen14b     Qwen3-14B + LoRA, 3 models, train
#   avibe       AvitoTech/avibe 8B + LoRA, 3 models, train
#   qwen14b5    Qwen3-14B + LoRA, 5 models, train+val, needs preds/q14b
#   avibe5      AvitoTech/avibe 8B + LoRA, 5 models, train+val
# env:   LIMIT=200    run on a sample, out: preds/<name>/sample_*
# in:    data/{train,val,test}.csv
# out:   preds/<name>/*.pkl.gz, existing files are skipped
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY:-python}
LIMIT=${LIMIT:-0}

for f in train.csv val.csv test.csv; do
  [ -f "data/$f" ] || { echo "data/$f is missing: put the files of the competition into data/"; exit 1; }
done
[ -f data/folds.csv ] || $PY src/make_folds.py --train data/train.csv --val data/val.csv --out data/folds.csv

todo() { [ "$LIMIT" != "0" ] || [ ! -f "preds/$1.pkl.gz" ]; }

# out: preds/rurob_l/trainval_fold<k>.pkl.gz, sets oof and test
span() {
  local k
  for k in 0 1 2 3 4; do
    if todo "rurob_l/trainval_fold$k"; then
      $PY src/train_span_model.py --model ai-forever/ruRoberta-large --revision 5192d064ca6ac67c14c40e017ce41612e010f05f \
        --name rurob_l --protocol trainval --fold "$k" --epochs 4 --lr 1.5e-5 --token_budget 3000 --max_bs 24 --opt adamw8bit --limit "$LIMIT"
    fi
    [ "$LIMIT" = "0" ] || break
  done
}

qwen1_7b() {
  local k
  for k in 0 1 2 3 4; do
    if todo "q17e1/trainval_fold$k"; then
      $PY src/train_llm.py --model Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
        --name q17e1 --protocol trainval --fold "$k" --epochs 1 --seed 1 --token_budget 4500 --lr 2e-4 --eval_every 9 --limit "$LIMIT"
    fi
    [ "$LIMIT" = "0" ] || break
  done
}

# sets_of <fold group>: sets to predict
sets_of() { if [ "$1" = "1,2" ]; then echo oof,val,test; else echo oof,test; fi; }

qwen4b() {
  local g fit
  local m="--model unsloth/Qwen3-4B-Instruct-2507-bnb-4bit --revision f12db89cd5156e090618dded9b4367f23f8f3b33 --quant -1"
  m="$m --name q4b --protocol trainonly --epochs 1 --seed 1 --token_budget 3000 --lr 2e-4 --eval_every 9 --infer_budget 2500"
  for g in 1,2 3,4 0; do
    todo "q4b/trainonly_fold${g//,/}" || continue
    if [ "$LIMIT" != "0" ]; then
      $PY src/train_llm.py $m --fold "$g" --sets "$(sets_of "$g")" --limit "$LIMIT"
      break
    fi
    fit=0
    [ "$g" = "0" ] && fit=11926
    [ -d "preds/q4b/adapter_trainonly_fold${g//,/}" ] || $PY src/train_llm.py $m --fold "$g" --train_only 1 --fit_rows "$fit"
    $PY src/train_llm.py $m --fold "$g" --predict_only 1 --sets "$(sets_of "$g")"
  done
}

# big_llm <name> <model> <revision>
# out: preds/<name>/trainonly_fold<group>.pkl.gz
big_llm() {
  local g
  for g in 1,2 3,4 0; do
    if todo "$1/trainonly_fold${g//,/}"; then
      LLM_SPLIT_LEN=1000000 $PY src/train_llm.py --model "$2" --revision "$3" --name "$1" --protocol trainonly --fold "$g" \
        --epochs 1 --seed 1 --token_budget 3000 --lr 2e-4 --eval_every 9 --grad_ckpt "${GRAD_CKPT:-0}" --infer_budget 16000 \
        --sets "$(sets_of "$g")" --limit "$LIMIT"
    fi
    [ "$LIMIT" = "0" ] || break
  done
}

# big_llm_tv <name> <model> <revision> [<fold for src/fill_fold.py> <name:groups>]
# out: preds/<name>/trainval_fold<k>.pkl.gz
big_llm_tv() {
  local k
  for k in 0 1 2 3 4; do
    if todo "$1/trainval_fold$k"; then
      if [ "$k" = "${4:-}" ]; then
        $PY src/fill_fold.py "$1" "$k" "$5"
      else
        LLM_SPLIT_LEN=1000000 $PY src/train_llm.py --model "$2" --revision "$3" --name "$1" --protocol trainval --fold "$k" \
          --epochs 1 --seed 1 --token_budget 3000 --lr 2e-4 --eval_every 9 --grad_ckpt "${GRAD_CKPT:-0}" --infer_budget 16000 \
          --limit "$LIMIT"
      fi
    fi
    [ "$LIMIT" = "0" ] || break
  done
}

case "${1:-}" in
  span)     span ;;
  qwen1.7b) qwen1_7b ;;
  qwen4b)   qwen4b ;;
  qwen14b)  big_llm q14b Qwen/Qwen3-14B 40c069824f4251a91eefaf281ebe4c544efd3e18 ;;
  avibe)    big_llm avibe AvitoTech/avibe 101f2ec423f0ae0ad069437b40407df1896f7cfd ;;
  qwen14b5) big_llm_tv q14b5 Qwen/Qwen3-14B 40c069824f4251a91eefaf281ebe4c544efd3e18 4 q14b:12,34,0 ;;
  avibe5)   big_llm_tv avibe5 AvitoTech/avibe 101f2ec423f0ae0ad069437b40407df1896f7cfd ;;
  *) sed -n '2,12p' "$0"; exit 1 ;;
esac
