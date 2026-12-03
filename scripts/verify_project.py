"""One-command local acceptance: saved evidence, frozen hashes, tests, offline bundle.

After cloning and git lfs pull, this command needs installed Python dependencies
but no raw data, network, GPU, model or browser.
"""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    for label, command in (
        ("Frozen hashes and all archived point estimates", ["scripts/verify_results.py"]),
        ("All synthetic and tamper-rejection tests", ["-m", "unittest", "discover", "-s", "tests", "-v"]),
        ("Offline showcase, embedded figures and render provenance", ["scripts/check_showcase_bundle.py"]),
    ):
        print(f"\n{label}", flush=True)
        subprocess.run([sys.executable, *command], cwd=ROOT, env=env, check=True)
    print("\nLOCAL ACCEPTANCE PASSED. Remote CI and physical laptop rehearsal are separate checks.")


if __name__ == "__main__":
    main()
