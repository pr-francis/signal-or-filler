"""Shared command dispatcher for local experiments."""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def dispatch(description, commands):
    """Pass all remaining arguments, including --help, to the chosen step."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=commands, help="step to run; use STEP --help for its arguments")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    target = commands[args.step]
    if callable(target):
        return target(args.args)
    module, *prefix = target.split()
    return subprocess.call([sys.executable, "-m", "analysis." + module, *prefix, *args.args], cwd=ROOT)
