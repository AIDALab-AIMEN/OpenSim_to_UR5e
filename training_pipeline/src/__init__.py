import sys
import os

_src_dir = os.path.dirname(os.path.abspath(__file__))
for _sub in ["environment", "training", "dataset"]:
    _p = os.path.join(_src_dir, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
