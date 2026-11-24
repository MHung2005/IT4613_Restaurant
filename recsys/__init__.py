"""Restaurant recommender system on the Yelp Open Dataset."""

import os
import sys
import time

# Single-threaded BLAS, set via the environment (before numpy loads BLAS) rather than with threadpoolctl,
# which cannot load DLLs from non-ASCII paths on Windows, e.g. ".../Hệ gợi ý/...".
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

# console/log output may be redirected with a legacy Windows code page; paths contain Vietnamese
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")


def log(msg: str) -> None:
    """Timestamped progress line of the pipeline entry points."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
