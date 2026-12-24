"""T1 pre-registered criteria (README T1), from results/T1/t1_summary.json and E015 (code-path check)."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "code", "qwen"))
import metrics  # noqa: E402

d = json.load(open(os.path.join(HERE, "results", "T1", "t1_summary.json")))
S = {k: np.asarray(v, float) for k, v in d["scores"].items()}


def HAB(k):
    return metrics.contrasts(S[k])


out = {"n": len(d["scene_ids"]), "identity": d["identity"], "identity_ok": d["identity_ok"]}
# T1.0
null = {arm: float(max(d["order_asymmetry"][f"{arm}|null"])) for arm in ("recall", "pair")}
hn = {arm: float(max(np.abs(HAB(f"{arm}|null")[0]).max(), np.abs(HAB(f"{arm}|null")[1]).max())) for arm in ("recall", "pair")}
out["T1.0"] = {"max_order_asym": null, "max_abs_H_A": hn, "pass": bool(max(null.values()) <= 1e-4 and max(hn.values()) <= 1e-4)}
# T1.1 / T1.2 (recall)
H = {c: HAB(f"recall|{c}")[0] for c in d["configs"]}
hu = float(H["usual"].mean())
yst = metrics.boot(np.mean, H["open_yst"])
out["T1.1"] = {"H_open_yst": yst, "H_usual": hu, "ratio": yst[0] / hu, "pass": bool(yst[0] >= 0.5 * hu and yst[1] > 0)}
out["T1.2"] = {c: {"H": float(H[c].mean()), "ratio": float(H[c].mean()) / hu,
                   "pass": bool(abs(H[c].mean()) <= 0.25 * hu)} for c in ("open_pos", "open_att", "open_zst")}
out["T1.2"]["pass"] = bool(all(v["pass"] for v in out["T1.2"].values()))
# T1.3 (pair)
Hp = {c: HAB(f"pair|{c}")[0] for c in d["configs"]}
py = metrics.boot(np.mean, Hp["open_yst"])
out["T1.3"] = {"H_open_yst": py, "pass": bool(py[0] < 0)}
# code path vs E015 (shared scenes 2100-2129)
e = json.load(open(os.path.join(ROOT, "results", "qwen", "E015", "main", "g15_summary.json")))
assert e["scene_ids"][:30] == d["scene_ids"]
cp = {}
for arm in ("recall", "pair"):
    for c in ("usual", "rw"):
        h15 = metrics.contrasts(np.asarray(e["scores"][f"{arm}|U|twin|{c}|W1"], float)[:30])[0]
        cp[f"{arm}|{c}"] = abs(float(h15.mean()) - float(HAB(f"{arm}|{c}")[0].mean()))
out["code_path_vs_E015"] = {"abs_diff_mean_H": cp, "pass": bool(max(cp.values()) <= 0.05)}
# logged
out["describe"] = d["describe"]
out["mean_A"] = {k: float(HAB(k)[1].mean()) for k in S}
out["mean_B"] = {k: float(HAB(k)[2].mean()) for k in S}
out["boot_H"] = {k: metrics.boot(np.mean, HAB(k)[0]) for k in S}
json.dump(out, open(os.path.join(HERE, "results", "T1", "t1_rules.json"), "w"), indent=1)
for k in ("T1.0", "T1.1", "T1.2", "T1.3", "code_path_vs_E015"):
    print(k, json.dumps(out[k]))
print()
print(f"{'config':10s} {'arm':7s} {'H':>7s} {'CI':>17s} {'A':>7s} {'B':>7s} {'strict':>6s} {'pair':>5s} {'yes':>5s}")
for arm in ("recall", "pair"):
    for c in d["configs"]:
        k = f"{arm}|{c}"
        b = out["boot_H"][k]
        ds = d["describe"][k]
        print(f"{c:10s} {arm:7s} {b[0]:7.2f} [{b[1]:6.2f}, {b[2]:6.2f}] {out['mean_A'][k]:7.2f} {out['mean_B'][k]:7.2f} "
              f"{ds['strict']:6.2f} {ds['pairing']:5.2f} {ds['yes_rate']:5.2f}")
