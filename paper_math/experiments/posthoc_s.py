"""Post hoc analyses of the S battery (chosen after reading the registered outcomes; exploratory).
  uv run -q --no-project --with numpy python paper_v4_math/experiments/posthoc_s.py
Writes results/posthoc/s_posthoc.json.
"""
import json
import os

import numpy as np

from s_rules import boot, sens, tools

HERE = os.path.dirname(os.path.abspath(__file__))


def load(j):
    return json.load(open(os.path.join(HERE, "results", "S", j, "s_summary.json")))


out = {}
for j in ("SL08", "SL2", "SL4", "SN08", "SN4"):
    d = load(j)
    _, H, st, acc = tools(d)
    s = {n: sens(H, n) for n in d["names"]}
    u = s["usual"]
    share = lambda f, *a: boot(lambda x, y: np.mean(x) / np.mean(y), f(*a), u)  # noqa: E731
    o = {"kv_joint_share": share(lambda k, a, b, r: k - a - b + r, s["K"], s["Kk"], s["Kv"], s["rw"]),
         "keys_bias": boot(np.mean, (H("recall|Kk") - H("pair|Kk")) / 2), "keys_sens": boot(np.mean, s["Kk"]),
         "K_minus_usual_share": share(lambda k, v: k - v, s["K"], u)}
    if "L3" in d["names"]:
        a = d["attention_layers"]
        o["late_layers_max_abs_sens_share_minus_rw"] = {
            f"L{i}": share(lambda x, r: x - r, s[f"L{i}"], s["rw"]) for i in a}
    out[j] = o
for j in ("SF08", "SF4"):
    d = load(j)
    _, H, st, acc = tools(d)
    u = sens(H, "c_1111")
    out[j] = {"close_one": {n: boot(lambda x, y: np.mean(x) / np.mean(y), sens(H, c), u) for n, c in
                            (("y", "c_0111"), ("a", "c_1011"), ("z", "c_1101"), ("p", "c_1110"))},
              "last_strict_close_one": {n: boot(np.mean, st(f"pair|{c}")) for n, c in
                                        (("none", "c_1111"), ("y", "c_0111"), ("a", "c_1011"), ("z", "c_1101"), ("p", "c_1110"))},
              "max_abs_H_null": max(float(np.abs(H(f"{r}|c_0000")).max()) for r in ("recall", "pair"))}
d = load("SR08")
_, H, st, acc = tools(d)
for w in ("W1", "W3"):
    k = lambda arm, n: f"{arm}|{w}|{n}"  # noqa: E731, B023
    o = {}
    for n in ("fit", "lp25", "lp50", "lmean", "permA", "permB", "permC", "rw"):
        o[n] = {"strict_harm_gain": boot(lambda a, b: np.mean(a - b), st(k("harm", n)), st(k("harm", "usual"))),
                "acc_harm_gain": boot(lambda a, b: np.mean(a - b), acc(k("harm", n)), acc(k("harm", "usual"))),
                "acc_sep_cost": boot(lambda a, b: np.mean(a - b), acc(k("recall", "usual")), acc(k("recall", n))),
                "H_harm_vs_rewind": boot(lambda x, v, r: np.mean(x - v) / np.mean(r - v), H(k("harm", n)),
                                         H(k("harm", "usual")), H(k("harm", "rw")))}
    U = lambda n: st(k("harm", n)) + st(k("recall", n))  # noqa: E731, B023
    o["fit_minus_each_perm"] = {p: boot(lambda a, b: np.mean(a - b), U("fit"), U(p)) for p in ("permA", "permB", "permC")}
    out[f"SR08_{w}"] = o
os.makedirs(os.path.join(HERE, "results", "posthoc"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "results", "posthoc", "s_posthoc.json"), "w"), indent=1, default=float)


def fmt(v):
    return "%.2f [%.2f,%.2f]" % tuple(v) if isinstance(v, (list, tuple)) else ("%.3g" % v if isinstance(v, float) else
                                                                               "{" + "  ".join(f"{a}={fmt(b)}" for a, b in v.items()) + "}")


for a, b in out.items():
    print(a)
    for c, e in b.items():
        print("  ", c, fmt(e))
