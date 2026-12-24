"""Text-only construction battery: which linguistic configurations does a text tower bind?
Usage: python battery.py MODEL"""
import sys, json, time
import numpy as np
from sklearn.linear_model import LogisticRegression
import lib, synth
from bprobe import bind_probe
key = sys.argv[1]
de = lib.DualEncoder(key)
N = 1000
items = synth.sample(N, seed=0)
ntr = int(0.7 * N)
FILL = ["big", "shiny", "plain"]
def C(fr, o):
    (a1, n1), (a2, n2) = (o[0][0], o[0][1]), (o[1][0], o[1][1])
    return {
        "pre_d1": f"a {a1} {n1} and a {a2} {n2}",
        "pre_d2": f"a {a1} big {n1} and a {a2} big {n2}",
        "pre_d3": f"a {a1} big shiny {n1} and a {a2} big shiny {n2}",
        "pre_d4": f"a {a1} big shiny plain {n1} and a {a2} big shiny plain {n2}",
        "two_sentences": f"a {a1} {n1}. a {a2} {n2}.",
        "next_to": f"a {a1} {n1} next to a {a2} {n2}",
        "relative": f"a {n1} that is {a1} and a {n2} that is {a2}",
        "predicative": f"the {n1} is {a1} and the {n2} is {a2}",
        "mixed_pre_rel": f"a {a1} {n1} and a {n2} that is {a2}",
        "mixed_rel_pre": f"a {n1} that is {a1} and a {a2} {n2}",
        "possessive": f"the {n1}'s color is {a1} and the {n2}'s color is {a2}",
        "of_color": f"a {n1} of {a1} color and a {n2} of {a2} color",
    }[fr]
FR = ["pre_d1", "pre_d2", "pre_d3", "pre_d4", "two_sentences", "next_to", "relative", "predicative",
      "mixed_pre_rel", "mixed_rel_pre", "possessive", "of_color"]

def probe_pos(E, which):
    """colour of the shape mentioned first (which=0) or second (which=1)."""
    accs = []
    for s in synth.SN:
        X, y, idx = [], [], []
        for n, it in enumerate(items):
            o = it["objs"][which]
            if o[1] == s: X.append(E[n]); y.append(synth.CN.index(o[0])); idx.append(n)
        X, y, idx = np.stack(X), np.array(y), np.array(idx)
        tr, te = idx < ntr, idx >= ntr
        if len(set(y[tr])) < 2 or te.sum() == 0: continue
        accs.append(LogisticRegression(max_iter=3000, C=1.0).fit(X[tr], y[tr]).score(X[te], y[te]))
    return float(np.mean(accs))

R = {"model": key}
t0 = time.time()
for fr in FR:
    T = lib.nrm(de.encode_text([C(fr, it["objs"]) for it in items])).numpy()
    Ts = lib.nrm(de.encode_text([C(fr, it["swap"]) for it in items])).numpy()
    R[fr] = {"bind_probe": bind_probe(T, Ts, items), "info_probe": bind_probe(T, Ts, items, C=1.0, std=True), "probe_first": probe_pos(T, 0), "probe_second": probe_pos(T, 1),
             "swap_dist": float(np.linalg.norm(T - Ts, axis=1).mean())}
    print(fr, R[fr], f"{time.time()-t0:.0f}s", flush=True)
json.dump(R, open(f"/home/claude/bind/results/battery_{key}.json", "w"), indent=1)
