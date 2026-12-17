"""costcast CLI: all = synthetic bill -> rolling backtest -> report (+ demo data)."""
import argparse
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="costcast")
    ap.add_argument("cmd", choices=["all", "evaluate", "report"])
    ap.add_argument("--root", default=".")
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.cmd in ("all", "evaluate"):
        from .evaluate import run

        run(root / "results")
    if a.cmd in ("all", "report"):
        from .report import run as report

        report(root / "results", root / "reports", root / "space")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
