"""POST HOC analysis of the R battery (written after reading R08 and R4; nothing here was registered).
Usage: uv run -q --no-project --with numpy python posthoc_r.py  ->  results/posthoc/r_posthoc.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "code", "qwen"), os.path.join(HERE, "..", "..", "code")]
from metrics import boot, contrasts  # noqa: E402

out = {}
for j in ("R08", "R4"):
    d = json.load(open(os.path.join(HERE, "results", j, "r_summary.json")))
    Q = {k: contrasts(np.asarray(v)) for k, v in d["scores"].items()}
    H = lambda k: Q[k][0]  # noqa: E731
    st = lambda k: (Q[k][0] > np.maximum(abs(Q[k][1]), abs(Q[k][2]))).astype(float)  # noqa: E731
    ratio = lambda a, b: boot(lambda x, y: np.mean(x) / np.mean(y), a, b)  # noqa: E731
    r = {}
    # order effect relative to the single-image contrast with the question state in the same condition
    r["order_over_single_z_open"] = ratio(H("recall|W1|usual"), H("alone|W1|alone"))
    r["order_over_single_z_closed"] = ratio(H("recall|W1|o_yap"), H("alone|W1|alone_z"))
    r["bias_sens"] = {}
    for w in ("W1", "W3"):
        for c in ("rw", "o_y", "o_ap", "o_yz", "o_yap", "usual"):
            a, b = H(f"recall|{w}|{c}"), H(f"pair|{w}|{c}")
            r["bias_sens"][f"{w}|{c}"] = {"bias": boot(lambda x, y: np.mean(x - y) / 2, a, b),
                                          "sens": boot(lambda x, y: np.mean(x + y) / 2, a, b)}
    for c in ("m_1000", "m_0111", "m_1011", "m_1101", "m_1110", "z_M", "z_C"):
        a, b = H(f"recall|W1|{c}"), H(f"pair|W1|{c}")
        r["bias_sens"][f"W1|{c}"] = {"bias": boot(lambda x, y: np.mean(x - y) / 2, a, b),
                                     "sens": boot(lambda x, y: np.mean(x + y) / 2, a, b)}
    r["strict"] = {f"{arm}|{c}": boot(np.mean, st(f"{arm}|W1|{c}")) for arm in ("recall", "pair")
                   for c in ("o_y", "o_ap", "o_yz", "o_yap", "usual", "m_1000", "m_0111", "z_M")}
    out[j] = r
p = os.path.join(HERE, "results", "posthoc", "r_posthoc.json")
json.dump(out, open(p, "w"), indent=1)
f = lambda t: f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"  # noqa: E731
for j, r in out.items():
    print("##", j, "order/single z open", f(r["order_over_single_z_open"]), "z closed", f(r["order_over_single_z_closed"]))
    for k, v in r["bias_sens"].items():
        print(f"  {k:12s} bias {f(v['bias']):24s} sens {f(v['sens'])}")
    print("  strict", {k: f(v) for k, v in r["strict"].items()})
