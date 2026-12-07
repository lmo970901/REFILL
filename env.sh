# source env.sh  -- puts the code folders on PYTHONPATH (the modules import each other by name)
REFILL="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REFILL
export PYTHONPATH="$REFILL/refill:$REFILL/baselines:$REFILL/eval:$REFILL/scripts/tables${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
