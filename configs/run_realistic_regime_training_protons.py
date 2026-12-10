"""Driver for configs/geant4_realistic_regime_training_proton.yaml: 4 chunks x 3 bands x 1000 protons, about 80 CPU-hours.

    python configs/run_realistic_regime_training_protons.py <data root> [workers]

Skips finished chunks, so it can be stopped and restarted. Asks Windows not to sleep while it runs (released when the process ends; no
power setting is changed).
"""

import ctypes
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA, WORKERS = Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "10"
CONFIG, EVENTS = ROOT / "configs/geant4_realistic_regime_training_proton.yaml", "1000"
LOGS = DATA / "geant4_realistic_regime_training_logs"


def say(text: str) -> None:
    with (LOGS / "driver.log").open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} {text}\n")


def main() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    say(f"driver pid {os.getpid()} workers {WORKERS}")
    for chunk in ("t01", "t02", "t03", "t04"):
        for energy in ("400", "800", "2000"):
            out = DATA / "geant4_realistic_regime_training_proton" / chunk / f"E{energy}GeV"
            if (out / "events.npz").exists():
                say(f"skip {chunk} {energy}")
                continue
            say(f"start {chunk} {energy} GeV")
            command = [sys.executable, "-m", "ams_ecal.geant4_simulation.geant4_backend", "run", "--sample", chunk, "--energy", energy]
            command += ["--events", EVENTS, "--workers", WORKERS, "--pilot-config", str(CONFIG), "--out", str(out)]
            with (LOGS / f"{chunk}_{energy}.log").open("w", encoding="utf-8") as log:
                done = subprocess.run(command, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, stdout=log, stderr=subprocess.STDOUT)
            say(f"end {chunk} {energy} GeV exit {done.returncode}")
    say("ALLDONE")


if __name__ == "__main__":
    main()
