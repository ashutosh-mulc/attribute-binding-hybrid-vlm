"""E007 gate tier (experiments/E007-confirm/README.md), one Kaggle session.

G7 (twin-first effect) and G8 (rewind with an unrelated earlier image, incl. the collateral check) come from
Qwen3.5-0.8B in float32 on dev seeds 2100-2149 (pair + recall arms of code/qwen/g7.py, --tier gate).
G9 (Qwen3.5-4B in float16 on the T4) comes from three runs on dev seeds 2000-2009, all arms, same session:
0.8B float32 and 0.8B float16 (the fp16 noise floor, like with like) and 4B float16.
Each run is g7.py in its own process, so GPU memory is freed between runs. Writes e007_gate_summary.json.

G9 checks (pre-registered):
  c1 every score finite in both float16 runs (DelimScaling excepted, logged)
  c2 0.8B float16 vs float32 on the same scenes, for clean, before, R1_state, T3_clean, T3_twin, T4_other:
     |mean dH| <= 0.10 and max per-scene |dH| <= 0.50
  c3 4B identities: same-route max < 1e-3 and I5 < 0.10
  c4 4B does the task: colour-replacement accuracy (clean) >= 0.90 and T3_clean pairing >= 0.80
  c5 4B feature path: |s(plain HF forward) - s(per-image features)| <= 0.05
Logged: seconds per scene; projected cost of the 4B main tier (300 test scenes, capped at 6 GPU h: if the projection
is higher, the 4B main tier takes the largest multiple of 50 scenes that fits, decided from timing only).

  python e007_gate.py --out DIR                    run everything, then summarize
  python e007_gate.py --out DIR --summarize-only   recompute the summary from existing run folders in DIR
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics  # noqa: E402

M08, M4B = "Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-4B"
G9_COMMON = ["--split", "dev", "--start", "0", "--n", "10", "--arms", "blank,pair,recall", "--route-n", "10",
             "--feat-check", "2"]
RUNS = [("g78_08b_fp32", ["--model", M08, "--dtype", "float32", "--split", "dev", "--start", "100", "--n", "50",
                          "--arms", "pair,recall", "--tier", "gate", "--route-n", "10"]),
        ("g9_08b_fp32", ["--model", M08, "--dtype", "float32", *G9_COMMON]),
        ("g9_08b_fp16", ["--model", M08, "--dtype", "float16", *G9_COMMON]),
        ("g9_4b_fp16", ["--model", M4B, "--dtype", "float16", *G9_COMMON])]
NOISE_CONDS = ["clean", "before", "R1_state", "T3_clean", "T3_twin", "T4_other"]
MAIN_N, CAP_H = 300, 6.0
G78_KEYS = [f"G7_{c}" for c in ("valid", "c1", "c2", "c3", "c4", "pass")] + \
           [f"G8_{c}" for c in ("valid", "c1", "c2", "c3", "c4", "pass")]


def load(root, name):
    p = os.path.join(root, name, "g7_summary.json")
    return json.load(open(p)) if os.path.exists(p) else None


def summarize(root):
    r78, r32, r16, r4 = (load(root, name) for name, _ in RUNS)
    out = {"runs": {}}
    for (name, _), r in zip(RUNS, (r78, r32, r16, r4)):
        out["runs"][name] = None if r is None else {
            k: r.get(k) for k in ("model", "dtype", "scene_ids", "valid", "finite", "finite_F1", "identity",
                                  "identity_same_route_max", "feature_path_max_delta", "s_per_scene", "timing_arm_s",
                                  "wall_s")}
    g = {f"gate/{k}": bool(r78.get(f"gate/{k}", False)) if r78 else False for k in G78_KEYS}

    g["gate/G9_c1"] = bool(r16 is not None and r4 is not None and r16["finite"] and r4["finite"])
    noise, c2 = {}, r32 is not None and r16 is not None
    if c2:
        for c in NOISE_CONDS:
            d = metrics.contrasts(np.array(r16["scores"][c]))[0] - metrics.contrasts(np.array(r32["scores"][c]))[0]
            noise[c] = {"mean_dH": float(np.mean(d)), "max_abs_dH": float(np.max(np.abs(d)))}
            c2 = c2 and bool(abs(noise[c]["mean_dH"]) <= 0.10 and noise[c]["max_abs_dH"] <= 0.50)
    out["fp16_noise_08b"] = noise
    g["gate/G9_c2"] = bool(c2)
    if r4 is not None:
        same, i5 = r4["identity_same_route_max"], r4["identity"].get("I5_iso_vs_pos", np.nan)
        g["gate/G9_c3"] = bool(same < 1e-3 and i5 < 0.10)
        rep, pair = r4["replacement_acc"]["clean"], r4["summary"]["T3_clean"]["pairing"]
        g["gate/G9_c4"] = bool(rep >= 0.90 and pair >= 0.80)
        g["gate/G9_c5"] = bool(r4.get("feature_path_max_delta", np.nan) <= 0.05)
        sps = r4["s_per_scene"]
        proj = sps * MAIN_N / 3600
        n_main = MAIN_N if proj <= CAP_H else int(CAP_H * 3600 / sps // 50 * 50)
        out["projection_4b"] = {"s_per_scene": sps, "projected_gpu_h_300": proj, "main_n": n_main,
                                "replacement_clean": rep, "T3_clean_pairing": pair}
    else:
        g["gate/G9_c3"] = g["gate/G9_c4"] = g["gate/G9_c5"] = False
    g["gate/G9_pass"] = all(g[f"gate/G9_c{i}"] for i in range(1, 6))
    out.update(g)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rc = {}
    if not a.summarize_only:
        for name, args in RUNS:
            t0 = time.time()
            print(f"=== {name}: {' '.join(args)}", flush=True)
            r = subprocess.run([sys.executable, "-u", os.path.join(HERE, "g7.py"), *args,
                                "--out", os.path.join(a.out, name)])
            rc[name] = {"returncode": r.returncode, "wall_s": time.time() - t0}
            print(f"=== {name}: exit {r.returncode} after {time.time() - t0:.0f} s", flush=True)
    res = summarize(a.out)
    res["returncodes"] = rc
    with open(os.path.join(a.out, "e007_gate_summary.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("fp16 noise (0.8B)", res["fp16_noise_08b"], flush=True)
    print("4B projection", res.get("projection_4b"), flush=True)
    print("GATE", {k: v for k, v in res.items() if k.startswith("gate/")}, flush=True)


if __name__ == "__main__":
    main()
