"""E026 gates G26, G27 and rules, from code/qwen/g26.py outputs. numpy only.

    uv run -q --no-project --with numpy -- python scripts/e026_rules.py <out.json> <run folder>/out [...]
    uv run -q --no-project --with numpy -- python scripts/e026_rules.py --compare <out.json> <hybrid out> <control out>

wrong = the model's answer is not the asked photo's answer (with two options it is then the lure's answer).
capture = P(wrong | lure shown) - P(wrong | control shown), over target-question pairs answered correctly alone in the
same format, both orders pooled. 95% intervals: bootstrap over components (groups that share a photo), 5,000 resamples,
seed 2027. The registration is experiments/E026-wrong-picture/README.md.
"""
import collections
import gzip
import json
import os
import sys

import numpy as np

YES = {"yes_no": ("Yes", "No"), "multiple_choice": ("A", "B")}


def load(folder):
    meta = json.load(open(os.path.join(folder, "g26_meta.json")))
    rows = [json.loads(line) for line in gzip.open(os.path.join(folder, "trials.jsonl.gz"), "rt")]
    for r in rows:
        yes, no = YES[r["kind"]]
        r["wrong"] = int((yes if r["score"] > 0 else no) != r["truth"])
    return meta, rows


def cluster_ci(num, den, n=5000, seed=2027):
    """Ratio of sums over clusters, with a bootstrap over clusters."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(num), (n, len(num)))
    vals = num[idx].sum(1) / den[idx].sum(1)
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return [float(num.sum() / den.sum()), float(lo), float(hi)]


def by_cluster(values):
    """values: list of (component, number) -> sums and counts per component."""
    s, c = collections.defaultdict(float), collections.defaultdict(int)
    for k, v in values:
        s[k] += v
        c[k] += 1
    keys = sorted(s)
    return [s[k] for k in keys], [c[k] for k in keys]


def differences(rows, fmt, n):
    """{(group, x, j, order): (component, kind, wrong with lure, wrong with control, lure first)} for known pairs."""
    known = {(r["group"], r["x"], r["j"]) for r in rows if r["fmt"] == fmt and r["arm"] == "alone" and not r["wrong"]}
    cell = collections.defaultdict(dict)
    for r in rows:
        if r["fmt"] == fmt and r["n"] == n and (r["group"], r["x"], r["j"]) in known:
            cell[(r["group"], r["x"], r["j"], r["order"])][r["arm"]] = r
    out = {}
    for key, c in cell.items():
        assert set(c) == {"lure", "control"}, (key, set(c))
        lure = c["lure"]
        out[key] = (lure["component"], lure["kind"], lure["wrong"], c["control"]["wrong"], lure["o_pos"] < lure["t_pos"])
    return out


def capture(cells):
    if not cells:
        return None
    s, c = by_cluster([(v[0], v[2] - v[3]) for v in cells])
    return {"capture": cluster_ci(s, c), "wrong_lure": float(np.mean([v[2] for v in cells])),
            "wrong_control": float(np.mean([v[3] for v in cells])), "pairs": len(cells)}


def compute(folder):
    meta, rows = load(folder)
    limit = 1e-3 if meta["dtype"] == "float32" else 0.10
    g = {"model": meta["model"], "dtype": meta["dtype"], "split": meta["split"], "groups": meta["groups"],
         "complete": bool(len(rows) == meta["trials"] and not meta["limit"]), "repeat": meta["repeat"],
         "mass": float(np.mean([r["mass"] for r in rows])), "formats": {}}
    for fmt in ("label", "ordinal"):
        alone = [r for r in rows if r["fmt"] == fmt and r["arm"] == "alone"]
        f = {"alone_accuracy": float(1 - np.mean([r["wrong"] for r in alone]))}
        for n in (2, 5):
            d = differences(rows, fmt, n)
            f[f"N{n}"] = capture(list(d.values()))
            for name, keep in (("yes_no", lambda v: v[1] == "yes_no"), ("two_option", lambda v: v[1] != "yes_no"),
                               ("lure_first", lambda v: v[4]), ("target_first", lambda v: not v[4])):
                f[f"N{n}_{name}"] = capture([v for v in d.values() if keep(v)])
        g["formats"][fmt] = f
    g["valid"] = bool(meta["finite"] and g["complete"] and meta["repeat"] <= limit
                      and g["formats"]["label"]["alone_accuracy"] >= 0.65)
    g["gate_pass"] = bool(g["valid"] and g["mass"] >= 0.5) if meta["split"] == "gate" else None
    primary = g["formats"]["label"]["N5"]
    g["primary_shown"] = None if primary is None else bool(
        g["valid"] and primary["capture"][0] >= 0.03 and primary["capture"][1] > 0)
    return g


def compare(hybrid, control):
    """capture(hybrid) - capture(control) on the pairs both models answered correctly alone."""
    a, b = load(hybrid)[1], load(control)[1]
    out = {}
    for fmt in ("label", "ordinal"):
        for n in (2, 5):
            da, db = differences(a, fmt, n), differences(b, fmt, n)
            keys = sorted(set(da) & set(db))
            s, c = by_cluster([(da[k][0], (da[k][2] - da[k][3]) - (db[k][2] - db[k][3])) for k in keys])
            out[f"{fmt}_N{n}"] = {"difference": cluster_ci(s, c), "pairs": len(keys)}
    return out


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        res = compare(sys.argv[3], sys.argv[4])
        for k, v in res.items():
            print(k, [round(x, 3) for x in v["difference"]], v["pairs"])
        json.dump(res, open(sys.argv[2], "w"), indent=1)
        sys.exit()
    res = []
    for folder in sys.argv[2:]:
        g = compute(folder)
        res.append(g)
        print(f"== {g['model']} {g['split']} groups {g['groups']} valid {g['valid']} complete {g['complete']} "
              f"mass {g['mass']:.2f}")
        for fmt, f in g["formats"].items():
            print(f"  {fmt:8s} alone accuracy {f['alone_accuracy']:.3f}")
            for n in (2, 5):
                v = f[f"N{n}"]
                if v:
                    print(f"    N={n}: wrong with lure {v['wrong_lure']:.3f}, with control {v['wrong_control']:.3f}, "
                          f"capture {v['capture'][0]:+.3f} [{v['capture'][1]:+.3f}, {v['capture'][2]:+.3f}] "
                          f"({v['pairs']} pairs)")
        if g["split"] == "gate":
            print("  gate pass:", g["gate_pass"])
        else:
            print("  label, N=5 meets the primary rule (decides only for Qwen3.5-4B):", g["primary_shown"])
    json.dump(res, open(sys.argv[1], "w"), indent=1)
