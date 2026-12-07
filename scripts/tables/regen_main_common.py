"""A02: tab_main_full_{first,later}_abs with every row on the questions REFILL also answered (export_abs_acc_common).
Same guard as regen_common.py: nothing in the working folder is written (sink_* here). usage: python regen_main_common.py"""
import builtins, os, sys
HERE = os.path.abspath(os.environ.get("REFILL_OUT", "paper_assets"))   # output folder
os.makedirs(HERE, exist_ok=True)
WD = os.path.abspath(os.environ.get("REFILL_RESULTS", os.getcwd()))   # folder with the result files
SHADOW = WD
_open = builtins.open
def guarded_open(file, mode="r", *a, **kw):
    if isinstance(file, (str, bytes, os.PathLike)) and any(c in mode for c in "wax+"):
        p = os.path.abspath(os.fsdecode(file))
        if p.startswith(WD + "/") and not p.startswith(HERE + "/"):   # the output folder may sit inside the results folder
            file = os.path.join(HERE, "sink_" + os.path.basename(p))
    return _open(file, mode, *a, **kw)
builtins.open = guarded_open
os.chdir(SHADOW)
sys.path.insert(0, SHADOW); sys.path.insert(0, HERE)
import export_abs_acc_common
sys.modules["export_abs_acc"] = export_abs_acc_common
import make_paper_assets as M
M.OUT = HERE
M.tab_main_full_abs()
