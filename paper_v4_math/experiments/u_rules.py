"""Rules of the U battery (README, section "U battery"). usage: u_rules.py <folder with u_summary.json> [...]"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s_rules  # noqa: E402  (puts code/qwen on the path)
from metrics import boot  # noqa: E402

UNIFORM = ("uni25", "uni50", "uni75", "unim")


def main(folder):
    d = json.load(open(os.path.join(folder, "u_summary.json")))
    out = {"model": d["model"], "fit_seed": d["fit_seed"], "n": len(d["ids"]), "finite": d["finite"],
           "path_ok": d["path_ok"], "grad_ok": d["grad_ok"], "first_order": {
               k: d["first_order"][k] for k in ("cos", "certificate", "crossfit_harm", "crossfit_recall")}}
    for w in ("W1", "W3"):
        sc = {k: v for k, v in d["scores"].items() if not k.startswith("alone")}
        sc["alone"] = d["scores"][f"alone|{w}"]  # each wording is compared with its own single-image score
        dd = {**d, "scores": sc}
        r = s_rules.repair(dd)
        _, H, st, _ = s_rules.tools(dd)
        o, r = r[w], {"alone": r["alone"], **r[w]}
        c = r["cells"]
        harm, u = o["harm"], H(f"harm|{w}|usual")
        r["readable"] = bool(harm[1] > 0)
        r["U1_fit_is_repair"] = c["fit"]["repair"]
        gain = boot(lambda f, z, a, b: np.mean(f - z) / np.mean(a - b), H(f"harm|{w}|fit"), H(f"harm|{w}|rw"), H("alone"), u)
        r["U2_rho_fit_minus_rw"], r["U2_pass"] = gain, bool(gain[1] > 0)
        r["U3_uniform_repairs"] = [n for n in UNIFORM if c[n]["repair"]]
        r["U3_pass"] = not r["U3_uniform_repairs"]
        r["U5_fit08_is_repair"] = c["fit08"]["repair"]
        r["repairs"] = [n for n in d["names"] if n != "usual" and c[n]["repair"]]
        out[w] = r
    fo = out["first_order"]
    out["U4_pass"] = bool(d["grad_ok"] and fo["certificate"]["max_violation"] > 1e-9 and fo["crossfit_harm"][1] > 0)
    json.dump(out, open(os.path.join(folder, "u_rules.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("W1", "W3")}))
    for w in ("W1", "W3"):
        print(w, json.dumps({k: v for k, v in out[w].items() if k[0] == "U" or k in ("harm", "readable", "repairs")}))
        for n, c in out[w]["cells"].items():
            f = lambda v: "%.2f [%.2f, %.2f]" % tuple(v)  # noqa: E731
            print("  %-7s" % n, "strict harm %.2f first %.2f last %.2f" % tuple(
                c[f"strict_{a}"][0] for a in ("harm", "recall", "pair")),
                "" if n == "usual" else f"rho {f(c['rho'])} cost {f(c['cost'])} repair {c['repair']}")


if __name__ == "__main__":
    for x in sys.argv[1:]:
        main(x)
