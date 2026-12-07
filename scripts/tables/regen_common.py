"""A03: tab_multiturn_methods_abs and tab_overview with every method restricted to REFILL's questions (per model
x task and turn), so that each displayed 'method vs dense' and the paired 'REFILL - method' use the same questions.
Runs make_paper_assets (addcrit/shadow_iv3f32, the manuscript source) with analyze_qaware replaced by
analyze_qaware_common.py. Nothing in the working folder is written: writes there go to sink_* here, and the
qaware_*.csv the tables read back come from those sinks.
    usage: python regen_common.py <out_dir>"""
import builtins
import os
import sys

OUT = os.path.abspath(sys.argv[1])
HERE = OUT   # sink_* files (redirected writes) go next to the tables
WD = os.path.abspath(os.environ.get("REFILL_RESULTS", os.getcwd()))   # folder with the result files
SHADOW = WD
_open = builtins.open


def guarded_open(file, mode="r", *a, **kw):
    if isinstance(file, (str, bytes, os.PathLike)):
        p = os.path.abspath(os.fsdecode(file))
        if p.startswith(WD + "/") and not p.startswith(OUT + "/"):   # the output folder may sit inside the results folder
            sink = os.path.join(HERE, "sink_" + os.path.basename(p))
            if any(c in mode for c in "wax+"):
                file = sink
            elif os.path.basename(p).startswith("qaware_") and os.path.exists(sink):
                file = sink
    return _open(file, mode, *a, **kw)


os.makedirs(OUT, exist_ok=True)
builtins.open = guarded_open
os.chdir(SHADOW)
sys.path.insert(0, SHADOW)
sys.path.insert(0, HERE)
import analyze_qaware_common  # noqa: E402
sys.modules["analyze_qaware"] = analyze_qaware_common
import make_paper_assets as M  # noqa: E402

M.OUT = OUT
mt = M.multiturn()
M.tab_multiturn_methods_abs(mt)
M.tab_overview()
