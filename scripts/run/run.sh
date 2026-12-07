#!/bin/bash
# Run the experiments behind one or more paper items (tables / figures), one worker per GPU.
#
#   bash scripts/run/run.sh <item>[,<item>...] [--gpus 0,1,2,3] [--results results] [--data data/parquet] [--dry-run]
#   bash scripts/run/run.sh all
#   bash scripts/run/run.sh --name 'mt25_doc3_ours'       # one run (regular expression on the run name)
#
# Items: T1-T5 (Tables 1-5), A1, B1-B5, C1, C2, D1 (appendix tables), F1, F7, F8, FC1 (figures), E (LLaVA-NeXT).
# Commands come from scripts/run/commands.tsv (one row per result file; the exact command of the paper run).
# A run whose <name>.csv already exists in the results folder is skipped, so an interrupted call can be repeated.
# Logs: <results>/<name>.log; progress: <results>/run_status.log (start / done lines with the remaining estimate).
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
ITEMS=""; NAME=""; GPUS=""; RESULTS=results; DATA_DIR=data/parquet; DRY=0
while [ $# -gt 0 ]; do
  case $1 in
    --gpus) GPUS=$2; shift 2;;
    --results) RESULTS=$2; shift 2;;
    --data) DATA_DIR=$2; shift 2;;
    --name) NAME=$2; shift 2;;
    --dry-run) DRY=1; shift;;
    *) ITEMS=$1; shift;;
  esac
done
[ -z "$ITEMS$NAME" ] && { sed -n 2,12p "$0"; exit 1; }
mkdir -p "$RESULTS"
export REFILL=$ROOT DATA=$(cd "$DATA_DIR" && pwd) RESULTS=$(cd "$RESULTS" && pwd)
export PYTHONPATH=$ROOT/refill:$ROOT/baselines:$ROOT/eval:$ROOT/scripts/tables${PYTHONPATH:+:$PYTHONPATH}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# the analysis scripts and a few harness checks read the parquets from the working directory
for f in "$DATA"/*.parquet; do [ -e "$RESULTS/$(basename "$f")" ] || ln -s "$f" "$RESULTS/"; done

Q=$RESULTS/.queue_$$.txt
python - "$ROOT/scripts/run/commands.tsv" "$ITEMS" "$NAME" "$RESULTS" > "$Q" <<'EOF'
import csv, os, re, sys
tsv, items, name, res = sys.argv[1:]
want = set(items.split(",")) if items and items != "all" else None
rows = list(csv.DictReader(open(tsv), delimiter="\t"))
sel = [r for r in rows if (want is None and not name) or (want and want & set(r["items"].split(",")))
       or (name and re.search(name, r["name"]))]
# GPU runs first, CPU-only steps (match files, token counts) last: they read the GPU runs' results
sel.sort(key=lambda r: (r["device"] == "cpu", r["name"]))
for r in sel:
    if not os.path.exists(os.path.join(res, r["name"] + (".json" if r["name"].endswith("_match") else ".csv"))):
        print("\t".join([r["name"], r["device"], r["minutes"] or "0", r["cmd"]]))
EOF
N=$(wc -l < "$Q"); M=$(awk -F'\t' '{s+=$3} END {printf "%.0f", s}' "$Q")
echo "$N runs to do, about $M GPU-minutes in total (RTX 5090; measured paper runs)"
[ "$N" -eq 0 ] && { rm -f "$Q"; exit 0; }
if [ $DRY -eq 1 ]; then cut -f1,3,4 "$Q"; rm -f "$Q"; exit 0; fi
if [ -z "$GPUS" ]; then
  # every GPU with less than 1 GB in use
  GPUS=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<1024{print $1}' | paste -sd,)
fi
[ -z "$GPUS" ] && { echo "no free GPU (use --gpus)"; exit 1; }
echo "GPUs: $GPUS"

worker() {   # one GPU: take the next line under a lock, run it, log start / done with the remaining estimate
  local gpu=$1
  while true; do
    exec 9>"$Q.lock"; flock 9
    line=$(head -n 1 "$Q"); [ -n "$line" ] && sed -i '1d' "$Q"
    left=$(awk -F'\t' '{s+=$3} END {printf "%.0f", s}' "$Q"); flock -u 9
    [ -z "$line" ] && break
    IFS=$'\t' read -r name dev mins cmd <<< "$line"
    [ "$dev" = cpu ] && vis="" || vis=$gpu
    echo "$(date '+%F %T') GPU $gpu start $name (~${mins} min; queue after this: ~${left} GPU-min)" | tee -a "$RESULTS/run_status.log"
    (cd "$RESULTS" && CUDA_VISIBLE_DEVICES=$vis bash -c "$cmd" > "$name.log" 2>&1)
    rc=$?
    echo "$(date '+%F %T') GPU $gpu done  $name (exit $rc)" | tee -a "$RESULTS/run_status.log"
  done
}
for g in ${GPUS//,/ }; do worker "$g" & done
wait
rm -f "$Q" "$Q.lock"
# names the analysis scripts read under a second name (same run)
tail -n +2 "$ROOT/scripts/run/aliases.tsv" | while IFS=$'\t' read -r link target; do
  [ -e "$RESULTS/$target.csv" ] && [ ! -e "$RESULTS/$link.csv" ] && ln -s "$target.csv" "$RESULTS/$link.csv"
done
grep -c "exit [^0]" "$RESULTS/run_status.log" > /dev/null && echo "some runs failed: grep 'exit [^0]' $RESULTS/run_status.log"
exit 0
