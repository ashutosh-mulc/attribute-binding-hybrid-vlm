"""Run one experiment config on this machine's GPU, with the same checks as the Kaggle launcher.

    uv run python scripts/run_local.py experiments/E024-documents/config.gate.yaml results/qwen/E024/gate
    uv run python scripts/run_local.py <config> <folder> --dry-run      # print the command only

Refuses if a required gate has not passed (scripts/gate_ledger.py) or if the code has uncommitted changes. Replaces the
Kaggle data path in the config with data/kaggle (or --data). Writes to <folder>/out, and to <folder>/run.json the commit,
the command, the GPU and the exit code. Refuses to write into a folder that already holds a run.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIP = ["code/synth.py", "code/bprobe.py", "code/qwen"]


def sh(*cmd):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)


def gpu():
    if not shutil.which("nvidia-smi"):  # missing in some containers; the result files also record the GPU through torch
        return None
    return sh("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader").stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("dest")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "kaggle"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    ov = cfg.get("override_gates")
    if ov:
        if ov.get("by") != "human" or not str(ov.get("reason", "")).strip():
            sys.exit("override_gates needs by: human and a reason")
        print(f"GATE OVERRIDE by {ov['by']} ({ov.get('date')}): {ov['reason']}")
    else:
        r = sh(sys.executable, "scripts/gate_ledger.py", "check", os.path.relpath(os.path.abspath(a.config), ROOT))
        print((r.stdout + r.stderr).strip())
        if r.returncode:
            sys.exit("blocked by the gate ledger")
    dest = os.path.abspath(a.dest)
    out = os.path.join(dest, "out")
    args = [a.data if str(x) == "/kaggle/input" else str(x) for x in cfg.get("args", [])]
    cmd = [sys.executable, "-u", os.path.join(ROOT, cfg["entry"]), *args, "--out", out]
    print(" ".join(cmd), flush=True)
    if a.dry_run:
        return
    dirty = sh("git", "status", "--porcelain", "--untracked-files=no", "--", *SHIP).stdout
    if dirty.strip():
        sys.exit(f"uncommitted changes in the code:\n{dirty}")
    if os.path.exists(os.path.join(dest, "run.json")) or (os.path.isdir(out) and os.listdir(out)):
        sys.exit(f"{dest} already holds a run")
    os.makedirs(out, exist_ok=True)
    rec = {"config": os.path.relpath(os.path.abspath(a.config), ROOT), "revision": sh("git", "rev-parse", "HEAD").stdout.strip(),
           "entry": cfg["entry"], "args": [str(x) for x in cfg.get("args", [])],
           "gpu": gpu(),
           "started": time.strftime("%Y-%m-%d %H:%M:%S %z")}
    t0 = time.time()
    with open(os.path.join(dest, "log.txt"), "w") as log:
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        code = p.wait()
    rec.update(exit_code=code, seconds=round(time.time() - t0, 1))
    json.dump(rec, open(os.path.join(dest, "run.json"), "w"), indent=1)
    sys.exit(code)


if __name__ == "__main__":
    main()
