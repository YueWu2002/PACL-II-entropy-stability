"""Print smooth transport L2 errors and adjacent-grid orders from completed runs."""
import argparse
import csv
import math
from pathlib import Path
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).resolve().parent / "runs")
args = parser.parse_args()
writer = csv.writer(sys.stdout)
writer.writerow(["method", "N", "L2", "order"])
for method in ("crkdg3", "ader3", "lwdg3"):
    previous = None
    for n in (20, 40, 80, 160):
        case = args.root / "6.1" / method / "j2" / f"{n}x1"
        with (case / "success.csv").open(newline="") as stream:
            summary, = csv.DictReader(stream)
        if float(summary["time"]) != 1 or int(summary["cells"]) != n:
            raise ValueError(f"Unexpected time or cell count in {case}")
        with (case / "square_exp" / "errors.csv").open(newline="") as stream:
            row, = csv.DictReader(stream)
        error = float(row["L2"])
        if not math.isfinite(error) or error <= 0:
            raise ValueError(f"Invalid L2 error in {case}")
        order = "" if previous is None else math.log2(previous / error)
        writer.writerow([method, n, error, order])
        previous = error
