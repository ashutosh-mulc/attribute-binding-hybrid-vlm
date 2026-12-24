"""Baseline accuracies, linguistic stratification, real-data geometry. Usage: python eval_real.py MODEL"""
import sys, json
import numpy as np
key = sys.argv[1]
D = "/home/claude/bind/data"
z = np.load(f"/home/claude/bind/cache/real_{key}.npz", allow_pickle=True)
ann = json.load(open(f"{D}/ling_ann.json"))
R = {"model": key}
f2i = {f: i for i, f in enumerate(z["sc_files"])}
splits = ["add_att", "add_obj", "replace_att", "replace_obj", "replace_rel", "swap_att", "swap_obj"]
R["sugarcrepe"] = {}
margins = {}
for s in splits:
    js = json.load(open(f"{D}/sugarcrepe/{s}.json")); vals = list(js.values())
    I = z["sc_img"][[f2i[v["filename"]] for v in vals]]
    m = (I * z[f"sc_{s}_pos"]).sum(1) - (I * z[f"sc_{s}_neg"]).sum(1)
    margins[s] = m
    R["sugarcrepe"][s] = float((m > 0).mean())
    # controls: image-agnostic prior (mean image) and shuffled images (5 permutations)
    mu = z["sc_img"].mean(0, keepdims=True)
    mb = (mu * z[f"sc_{s}_pos"]).sum(1) - (mu * z[f"sc_{s}_neg"]).sum(1)
    sh = []
    for seed in range(5):
        Ip = I[np.random.RandomState(seed).permutation(len(I))]
        sh.append(float((((Ip * z[f"sc_{s}_pos"]).sum(1) - (Ip * z[f"sc_{s}_neg"]).sum(1)) > 0).mean()))
    R.setdefault("sc_blind", {})[s] = float((mb > 0).mean())
    R.setdefault("sc_shuffled", {})[s] = float(np.mean(sh))
    R.setdefault("sc_image_dependence", {})[s] = float(np.mean(np.sign(m) != np.sign(mb)))
# SugarCrepe++
R["scpp"] = {}
for s in ["swap_att", "swap_obj", "replace_att", "replace_obj", "replace_rel"]:
    I = z["sc_img"][[f2i[f] for f in z[f"scpp_{s}_files"]]]
    c1, c2, ng = z[f"scpp_{s}_cap1"], z[f"scpp_{s}_cap2"], z[f"scpp_{s}_neg"]
    s1, s2, sn = (I * c1).sum(1), (I * c2).sum(1), (I * ng).sum(1)
    R["scpp"][s] = {"itt_cap1": float((s1 > sn).mean()), "itt_cap2": float((s2 > sn).mean()),
                    "itt_both": float(((s1 > sn) & (s2 > sn)).mean()),
                    "tot": float(((c1 * c2).sum(1) > (c1 * ng).sum(1)).mean()),
                    "paraphrase_cos": float((c1 * c2).sum(1).mean()), "neg_cos": float((c1 * ng).sum(1).mean())}
    if s == "swap_att":
        fr = ann["scpp_swap_att_frames"]
        ids = [str(i) for i in range(len(c1))]
        for lab in ["attributive", "predicative"]:
            mk = np.array([fr[i]["cap2"] == lab for i in ids])
            R["scpp"][s][f"itt_cap2_{lab}"] = [float((s2 > sn)[mk].mean()), int(mk.sum())]
# ARO
I = z["aro_img"]; m = (I * z["aro_pos"]).sum(1) - (I * z["aro_neg"]).sum(1)
R["aro_vga"] = float((m > 0).mean())
mu = I.mean(0, keepdims=True)
R["aro_blind"] = float((((mu * z["aro_pos"]).sum(1) - (mu * z["aro_neg"]).sum(1)) > 0).mean())
Ip = I[np.random.RandomState(0).permutation(len(I))]
R["aro_shuffled"] = float((((Ip * z["aro_pos"]).sum(1) - (Ip * z["aro_neg"]).sum(1)) > 0).mean())
meta = json.loads(str(z["aro_meta"]))
COL = set("red orange yellow green blue purple pink brown black white gray grey silver gold tan beige".split())
cls = []
for a in meta["attributes"]:
    nc = sum(x.split()[-1] in COL for x in a)
    cls.append({2: "color-color", 1: "color-other", 0: "other-other"}[nc])
cls = np.array(cls)
R["aro_by_class"] = {c: [float((m[cls == c] > 0).mean()), int((cls == c).sum())] for c in ["color-color", "color-other", "other-other"]}

# Linguistic stratification on SugarCrepe swap_att clean two-token swaps
sw = ann["swap_att"]; m = margins["swap_att"]
keys = list(json.load(open(f"{D}/sugarcrepe/swap_att.json")).keys())
rows = [(sw[k], m[j]) for j, k in enumerate(keys)]
strat = {}
def add(name, val, mm):
    strat.setdefault(name, {}).setdefault(val, []).append(float(mm > 0))
for a, mm in rows:
    add("kind", a["kind"], mm)
    if a["kind"] != "swap2": continue
    add("frame", a["frame"], mm)
    add("max_dep_dist", "1" if max(a["dep_dist"]) == 1 else ">=2", mm)
    add("gap", "<=3" if a["gap"] <= 3 else ("4-6" if a["gap"] <= 6 else ">=7"), mm)
    add("last_from_end", "<=3" if min(a["from_end"]) <= 3 else (">=4"), mm)
    add("classes", "+".join(sorted(a["classes"])), mm)
R["swap_att_strata"] = {g: {v: [float(np.mean(x)), len(x)] for v, x in d.items()} for g, d in strat.items()}

# Real-data geometry: text binding subspace (COCO parser swaps) vs concept subspace (replacements)
def basis(M, k):
    return np.linalg.svd(M, full_matrices=False)[2][:k].T
if "fit_cap" not in z:
    json.dump(R, open(f"/home/claude/bind/results/eval_{key}.json", "w"), indent=1); print(json.dumps(R["sugarcrepe"])); raise SystemExit
c = z["fit_cap"]; ms, mr = z["fit_swap_mask"], z["fit_replace_mask"]
dB = c[ms] - z["fit_swap"][ms]; dC = c[mr] - z["fit_replace"][mr]
Ifit = z["fit_img"]
dd = c.shape[1]
geo = {}
Ic = Ifit - Ifit.mean(0)
Tc = c - c.mean(0)
for k in [4, 8, 16, 32]:
    B, C = basis(dB, k), basis(dC, k)
    rnd = np.linalg.qr(np.random.RandomState(0).randn(dd, k))[0]
    v = lambda X, U: float(((X @ U) ** 2).sum(1).mean() / (X ** 2).sum(1).mean())
    geo[k] = {"img_var_in_bind": v(Ic, B), "img_var_in_concept": v(Ic, C), "img_var_random": v(Ic, rnd),
              "txt_var_in_bind": v(Tc, B), "txt_var_in_concept": v(Tc, C),
              "bind_concept_cos2": float(np.mean(np.linalg.svd(B.T @ C, compute_uv=False) ** 2))}
R["real_geometry"] = geo
R["norms"] = {"swap_dT": float(np.linalg.norm(dB, axis=1).mean()), "replace_dT": float(np.linalg.norm(dC, axis=1).mean())}
json.dump(R, open(f"/home/claude/bind/results/eval_{key}.json", "w"), indent=1)
print(json.dumps({k: R[k] for k in ["sugarcrepe", "sc_blind", "sc_shuffled", "aro_vga", "aro_blind", "aro_shuffled", "aro_by_class"]}, indent=0))
print(json.dumps(R["scpp"]["swap_att"]))
print(json.dumps(R["swap_att_strata"], indent=0))
print(json.dumps(R["real_geometry"], indent=0), R["norms"])
