"""Background daemon: periodically syncs GPU-Node run telemetry & newly generated SVGs and rebuilds monitor_data.json."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

SYNC_SCRIPT = Path(__file__).resolve().parent / "sync_and_build_monitor.py"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=25)
    ap.add_argument("--run-name", default="ms_swift_v2_full_5ep")
    ap.add_argument("--remote-dir", default="./runs/ms_swift_v2_full_5ep")
    args = ap.parse_args()

    while True:
        try:
            subprocess.run(
                [
                    sys.executable,
                    str(SYNC_SCRIPT),
                    "--run-name", args.run_name,
                    "--remote-dir", args.remote_dir,
                ],
                check=False,
                timeout=90,
            )
        except Exception as exc:
            print(f"[live_sync] error: {exc}", flush=True)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
