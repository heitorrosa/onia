"""Run every solutions kata and report PASS/FAIL per kata.

Usage: python 01-fixation-problems/run_all.py

Each solutions/kata.py is executed as __main__ so its assert block runs.
Prints one PASS line per kata and exits non-zero if any kata fails.
"""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    failures = 0
    for path in sorted(ROOT.glob("*/*/solutions/kata.py")):
        group, kata = path.parts[-4], path.parts[-3]
        label = f"{group}/{kata}"
        try:
            runpy.run_path(str(path), run_name="__main__")
        except Exception as exc:  # noqa: BLE001 - report any failure
            failures += 1
            print(f"FAIL {label}: {type(exc).__name__}: {exc}")
        else:
            print(f"PASS {label}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
