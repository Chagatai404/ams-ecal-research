"""Finish the training protons, then produce the training electrons (configs/geant4_realistic_regime_training_electron.yaml).

    pythonw configs/run_realistic_regime_training_electrons.py <data root>

1. Waits while a proton driver (run_realistic_regime_training_protons.py) is running, then runs it once more: it skips finished batches,
   so this only resumes protons that a restart interrupted.
2. Runs the electron batches u01..u04 x 400/800 GeV, interleaved, skipping finished ones; a batch that leaves no events.npz is tried
   once more.
3. Survives a Windows restart: it adds a per-user startup entry (HKCU Run) that starts it again at logon, and removes it when
   everything is done.
Only one instance runs at a time. Asks Windows not to sleep while it runs (no power setting is changed). Log: <data>/geant4_realistic_regime_training_logs/chain.log
"""

import ctypes
import os
import subprocess
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(sys.argv[1]).resolve()
LOGS = DATA / "geant4_realistic_regime_training_logs"
CONFIG = ROOT / "configs/geant4_realistic_regime_training_electron.yaml"
PROTON_DRIVER = ROOT / "configs/run_realistic_regime_training_protons.py"
ELECTRON_WORKERS, EVENTS = "14", "250"
TASK = "AMSECALTrainingProduction"
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def say(text: str) -> None:
    with (LOGS / "chain.log").open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ} {text}\n")


def others_running(script: str) -> list[int]:
    """Processes running ``script``, except this one and its ancestors (the venv's python.exe is a launcher that starts the real
    interpreter as a child with the same command line)."""

    me = {os.getpid(), *(p.pid for p in psutil.Process().parents())}
    found = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            if p.info["pid"] not in me and any(script in part for part in (p.info["cmdline"] or [])):
                found.append(p.info["pid"])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return found


def python() -> str:
    """Console python next to the running interpreter, for the children."""

    candidate = Path(sys.executable).with_name("python.exe")
    return str(candidate if candidate.exists() else sys.executable)


def register_restart_task() -> None:
    """Per-user startup entry (HKCU Run; a logon task needs administrator rights, which this account's processes do not have)."""

    import winreg

    pythonw = Path(sys.executable).with_name("pythonw.exe")
    command = f'"{pythonw if pythonw.exists() else sys.executable}" "{Path(__file__).resolve()}" "{DATA}"'
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
        winreg.SetValueEx(key, TASK, 0, winreg.REG_SZ, command)
    say(f"startup entry HKCU\\{RUN_KEY}\\{TASK} = {command}")


def remove_restart_task() -> None:
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
            winreg.DeleteValue(key, TASK)
        say("startup entry removed")
    except FileNotFoundError:
        say("startup entry was already absent")


def wait_for_protons() -> None:
    announced = False
    while pids := others_running(PROTON_DRIVER.name):
        if not announced:
            say(f"waiting for the proton driver (pid {pids})")
            announced = True
        time.sleep(60)
    say("running the proton driver to resume any unfinished proton batch")
    done = subprocess.run([python(), str(PROTON_DRIVER), str(DATA)], cwd=ROOT, creationflags=NO_WINDOW, check=False)
    say(f"proton driver exit {done.returncode}")


def electrons() -> bool:
    complete = True
    for chunk in ("u01", "u02", "u03", "u04"):
        for energy in ("400", "800"):
            out = DATA / "geant4_realistic_regime_training_electron" / chunk / f"E{energy}GeV"
            for attempt in (1, 2):
                if (out / "events.npz").exists():
                    say(f"electron {chunk} {energy} GeV present")
                    break
                say(f"start electron {chunk} {energy} GeV (attempt {attempt})")
                command = [python(), "-m", "ams_ecal.geant4_simulation.geant4_backend", "run", "--sample", chunk, "--energy", energy]
                command += ["--events", EVENTS, "--workers", ELECTRON_WORKERS, "--pilot-config", str(CONFIG), "--out", str(out)]
                with (LOGS / f"electron_{chunk}_{energy}.log").open("w", encoding="utf-8") as log:
                    done = subprocess.run(command, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, stdout=log, stderr=subprocess.STDOUT, creationflags=NO_WINDOW, check=False)
                say(f"end electron {chunk} {energy} GeV exit {done.returncode}")
            complete &= (out / "events.npz").exists()
    return complete


def main() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    if pids := others_running(Path(__file__).name):
        say(f"another chain driver is running (pid {pids}); this one ({os.getpid()}) exits")
        return
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    say(f"chain driver pid {os.getpid()}")
    register_restart_task()
    wait_for_protons()
    if electrons():
        say("ALLDONE")
        remove_restart_task()
    else:
        say("electron batches missing after two attempts; startup entry kept so a restart retries them")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        say("CRASH " + traceback.format_exc().replace("\n", " | "))
        raise
