import os
import sys

if "schedule" in sys.argv:  # it runs all day
    # The math library sets aside about 30 MB per processor core, twice, in every program. Nothing
    # here needs that, and one thread gives the same forecasts (checked bit by bit, 2026-12-23).
    # Must come before numpy loads.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from wintrader.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
