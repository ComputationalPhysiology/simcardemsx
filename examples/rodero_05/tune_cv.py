"""Tune ``CV_F`` of ``main.py``, the fibre velocity of the Durrer activation, on the case.

Bisects the fibre velocity until the span of :func:`main.durrer_activation_times` over
the myocardium's vertices (:func:`main.myocardium_range`) is within ``--rtol`` of the span
of the case's LAT map over the same vertices. The span falls as the velocity rises, and
the sheet and normal velocities stay 2/3 and 1/3 of it. Each step prints the velocity and
the span; the last line is the result, which goes into ``CV_F`` by hand, with the date and
the numbers in its comment. The whole bisection takes seconds. Serial only::

    cd examples/rodero_05
    python3 tune_cv.py --case-dir ../../third-party/physcardems/cases/rodero_05
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# As in main.py: examples/ on the path, so that this directory is the rodero_05 package.
sys.path.insert(0, str(HERE.parent))
from rodero_05 import main as rodero  # noqa: E402
from rodero_05.case import Case, load_case  # noqa: E402


def span(case: Case, cv_f: float) -> float:
    """The span, in ms, of the Durrer activation times over the myocardium's vertices,
    with ``CV_F`` = ``cv_f`` mm/ms."""
    rodero.CV_F = cv_f
    low, high = rodero.myocardium_range(case, rodero.durrer_activation_times(case).x.array)
    return high - low


def tune(case: Case, low: float, high: float, rtol: float, max_steps: int = 30) -> float:
    """Bisect ``CV_F`` on [``low``, ``high``] (mm/ms) until the span is within ``rtol``
    of the LAT's; return it. Raises ``ValueError`` if the LAT's span is not between the
    spans at the two ends."""
    lat_low, lat_high = rodero.myocardium_range(case, case.lat_ms)
    target = lat_high - lat_low
    print(f"target: the LAT's span over the myocardium, {target:.4f} ms", flush=True)
    ends = {cv: span(case, cv) for cv in (low, high)}
    for cv, value in ends.items():
        print(f"CV_F {cv:.6f} mm/ms: span {value:.4f} ms", flush=True)
    if not ends[high] <= target <= ends[low]:
        raise ValueError(f"The target {target:.4f} ms is outside the spans {ends} of the ends")
    for _ in range(max_steps):
        middle = 0.5 * (low + high)
        value = span(case, middle)
        print(f"CV_F {middle:.6f} mm/ms: span {value:.4f} ms", flush=True)
        if abs(value - target) <= rtol * target:
            return middle
        if value > target:
            low = middle
        else:
            high = middle
    raise ValueError(f"No CV_F within {rtol} of the target after {max_steps} bisections")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tune CV_F of main.py on the rodero_05 case.")
    parser.add_argument("--case-dir", type=Path, default=rodero.DEFAULT_CASE_DIR)
    parser.add_argument("--low", type=float, default=0.3, help="mm/ms")
    parser.add_argument("--high", type=float, default=1.5, help="mm/ms")
    parser.add_argument("--rtol", type=float, default=1e-3)
    args = parser.parse_args(argv)
    case = load_case(args.case_dir)
    cv_f = tune(case, args.low, args.high, args.rtol)
    print(f"CV_F = {cv_f:.6f} mm/ms gives {span(case, cv_f):.4f} ms", flush=True)


if __name__ == "__main__":
    main()
