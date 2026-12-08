import os
import sys
from pathlib import Path
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:8])
P=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(P/"openpi/src"),str(P/"openpi/packages/openpi-client/src"),str(P.parents[2])]
