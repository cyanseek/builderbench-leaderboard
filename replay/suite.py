"""Run the listed official tasks, in order, in independent processes."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("tasks", type=Path)
    cli.add_argument("--output", type=Path, default=Path("results"))
    args = cli.parse_args()
    plan = json.loads(args.tasks.read_text())["tasks"]
    if len(plan) != 51 or len(set(plan)) != 51:
        raise RuntimeError("Expected the full released suite")
    scripts = Path(__file__).resolve().parent

    def snapshot():
        return {
            f: hashlib.sha256((scripts / f).read_bytes()).hexdigest()
            for f in ("planner.py", "entry.py", "suite.py")
        }

    frozen = snapshot()
    args.output.mkdir(exist_ok=False, parents=True)
    (args.output / "frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
    logs = args.output / "logs"
    logs.mkdir()
    for task in plan:
        if snapshot() != frozen:
            raise RuntimeError("Source changed")
        with (logs / (task + ".log")).open("xb") as log:
            proc = subprocess.run(
                [sys.executable, str(scripts / "entry.py"), task, "--output", str(args.output)],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if proc.returncode:
            raise RuntimeError(f"Runner failed for {task}. Check {logs}/{task}.log")
        msg = (logs / (task + ".log")).read_text(errors="replace").splitlines()[-1]
        if not msg.startswith("evaluated "):
            raise RuntimeError(msg)
        print(msg, flush=True)
    if snapshot() != frozen:
        raise RuntimeError("Source changed")


if __name__ == "__main__":
    main()
