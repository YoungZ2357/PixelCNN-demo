#!/usr/bin/env bash
# Commit-row experiment, whole pipeline, safe to re-run after an interruption.
#
#   bash run_all.sh            # model seeds, then test seeds
#   bash run_all.sh model      # only model seeds  -> experiments/results/commit_row/main
#   bash run_all.sh test       # only test seeds   -> experiments/results/commit_row/test
#   bash run_all.sh post       # no sampling: only summarize / plots / posterior / export for every
#                              # result folder that already has results.npz (e.g. the ones shipped
#                              # in the bundle), no verify
#   bash run_all.sh sens       # tau / entropy / N sensitivity: test seeds again with N = $SENS_N
#                              # (default 128) -> .../test_n128 with its nested check against test/,
#                              # then the post steps (incl. sensitivity.py) for main/ and test/
#
# Environment variables (optional):
#   PY=python3        python interpreter (default: python)
#   VERIFY=quick      quick = checks 1 and 3 (default); full = also check 2 (~15 min on CPU); skip
#   CHUNK=1024        images per chunk; keep it the same when resuming an interrupted run
#   EXTRA="..."       extra arguments for run.py (e.g. "--N 64"); changing them later means a new
#                     run, not a resume
#   SENS_N=128        completions per (seed, r) for the sens mode; output folder test_n$SENS_N
#
# Every step is skipped when its output already exists; an interrupted run.py resumes from
# <out-dir>/partial/. Logs go to logs/. At the end everything is packed into
# commit_row_results.tgz.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
VERIFY=${VERIFY:-quick}
CHUNK=${CHUNK:-1024}
EXTRA=${EXTRA:-}
SENS_N=${SENS_N:-128}
WHICH=${1:-both}
OUT=experiments/results/commit_row
mkdir -p logs "$OUT"
export PYTHONUNBUFFERED=1

log() { echo "[$(date '+%F %T')] $*" | tee -a logs/run_all.log; }

log "python: $($PY -c 'import sys, torch; print(sys.version.split()[0], "torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")')"

if [ "$WHICH" != "post" ] && [ "$VERIFY" != "skip" ] && [ ! -f "$OUT/dev/verify.json" ]; then
  checks=1,3; [ "$VERIFY" = "full" ] && checks=1,2,3
  log "verify (checks $checks)"
  $PY experiments/commit_row/verify.py --checks "$checks" --chunk-size "$CHUNK" 2>&1 | tee logs/verify.log
fi

run_one() {  # $1 = model|test, $2 = output dir name, $3... = more run.py arguments
  local src=$1 name=$2 dir=$OUT/$2
  shift 2
  if [ ! -f "$dir/results.npz" ]; then
    log "run.py --seed-source $src $* -> $dir"
    # shellcheck disable=SC2086
    $PY experiments/commit_row/run.py --seed-source "$src" --out-dir "$dir" --chunk-size "$CHUNK" $EXTRA "$@" \
      2>&1 | tee -a "logs/run_$name.log"
  else
    log "$dir/results.npz exists, skipping run.py"
  fi
  post_one "$name"
}

post_one() {  # $1 = output dir name
  local dir=$OUT/$1
  log "summarize / plots / posterior / export for $dir"
  $PY experiments/commit_row/summarize.py --run "$dir" 2>&1 | tee -a "logs/post_$1.log"
  $PY experiments/commit_row/plots.py --run "$dir" 2>&1 | tee -a "logs/post_$1.log"
  $PY experiments/commit_row/posterior.py --run "$dir" 2>&1 | tee -a "logs/post_$1.log"
  $PY experiments/commit_row/export_demo.py --run "$dir" 2>&1 | tee -a "logs/post_$1.log"
  sens_one "$1"
}

sens_one() {  # $1 = output dir name; tau sweep, entropy estimators, nested N (no sampling)
  local dir=$OUT/$1 ref=()
  # a larger-N rerun of the test seeds is checked against the N = 32 test run
  if [[ "$1" == test_n* ]] && [ -f "$OUT/test/results.npz" ]; then ref=(--nested-ref "$OUT/test"); fi
  $PY experiments/commit_row/sensitivity.py --run "$dir" ${ref[@]+"${ref[@]}"} 2>&1 | tee -a "logs/post_$1.log"
}

case "$WHICH" in
  model) run_one model main ;;
  test)  run_one test test ;;
  both)  run_one model main; run_one test test ;;
  post)  for d in "$OUT"/*/; do n=$(basename "$d"); if [ -f "$d/results.npz" ] && [ "$n" != dev ]; then post_one "$n"; fi; done ;;
  sens)  run_one test "test_n$SENS_N" --N "$SENS_N"
         # the N = 32 runs need their posterior for r*_post; post_one ends with sens_one
         for n in main test; do if [ -f "$OUT/$n/results.npz" ]; then post_one "$n"; fi; done ;;
  *) echo "usage: bash run_all.sh [model|test|both|post|sens]"; exit 2 ;;
esac

if [ -f "$OUT/main/posterior/posterior.npz" ] && [ -f "$OUT/test/posterior/posterior.npz" ]; then
  log "compare main vs test -> $OUT/compare, $OUT/INDEX.md"
  $PY experiments/commit_row/compare.py 2>&1 | tee -a logs/compare.log
fi

tar czf commit_row_results.tgz --exclude='*/partial' "$OUT" logs
log "done: commit_row_results.tgz ($(du -h commit_row_results.tgz | cut -f1))"
