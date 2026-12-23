"""Run python restore_runs.py in a Git clone before reanalyzing the saved EEG runs."""
from pathlib import Path
from subprocess import run

ROOT = Path(__file__).resolve().parent
SNAPSHOT = "e5ab5a0a21aa4a63fed491dd27dd9543d3458d5d"
FOLDERS = (
    "agentic_search/runs/source_only",
    "agentic_search/runs/supplemental",
    "agentic_search/ieee_access_revision/results/controller_logs",
    "agentic_search/ieee_access_revision/results/continuations",
)


def restore():
    missing = []
    for folder in FOLDERS:
        path = ROOT / folder
        if path.exists() or path.is_symlink():
            print(f"Skipped existing {folder}")
        else:
            missing.append(folder)
    if not missing:
        return
    if run(["git", "cat-file", "-e", SNAPSHOT], cwd=ROOT).returncode:
        raise SystemExit(f"Use a full Git clone or run git fetch origin {SNAPSHOT} and retry.")
    run(["git", "restore", "--worktree", "--source", SNAPSHOT, "--", *missing], cwd=ROOT, check=True)


if __name__ == "__main__":
    restore()
