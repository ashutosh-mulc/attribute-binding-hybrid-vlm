"""Re-analyse G0 caches with the twin probe (exact BoW ceiling 0.5). Usage: python g0_twin.py MODEL..."""
import sys, json, numpy as np
import synth
from bprobe import bind_probe
for key in sys.argv[1:]:
    z = np.load(f"/home/claude/bind/cache/g0_{key}.npz")
    N = z["I_objs"].shape[0]; items = synth.sample(N, seed=0)
    R = json.load(open(f"/home/claude/bind/results/g0_{key}.json"))
    R["twin_image"] = bind_probe(z["I_objs"], z["I_swap"], items)
    R["twin_image_pre"] = bind_probe(z["Ipre_objs"].astype(np.float32), z["Ipre_swap"].astype(np.float32), items)
    R["twin_text"] = {fr: bind_probe(z[f"T_{fr}_objs"], z[f"T_{fr}_swap"], items) for fr in synth.FRAMES}
    R["twin_text_pre"] = {fr: bind_probe(z[f"Tpre_{fr}_objs"].astype(np.float32), z[f"Tpre_{fr}_swap"].astype(np.float32), items) for fr in synth.FRAMES}
    R["info_image"] = bind_probe(z["I_objs"], z["I_swap"], items, C=1.0, std=True)
    R["info_text"] = {fr: bind_probe(z[f"T_{fr}_objs"], z[f"T_{fr}_swap"], items, C=1.0, std=True) for fr in synth.FRAMES}
    I, Is = z["I_objs"], z["I_swap"]
    R["group"] = {}
    for fr in synth.FRAMES:
        T, Ts = z[f"T_{fr}_objs"], z[f"T_{fr}_swap"]
        G = ((I - Is) * (T - Ts)).sum(1)
        cs = G / (np.linalg.norm(I - Is, axis=1) * np.linalg.norm(T - Ts, axis=1))
        R["group"][fr] = {"acc": float((G > 0).mean()), "cos_mean": float(cs.mean()), "cos_std": float(cs.std())}
    Ir = z["I_rep"]; T, Tr = z["T_prenominal_objs"], z["T_prenominal_rep"]
    G = ((I - Ir) * (T - Tr)).sum(1)
    R["group_concept"] = {"acc": float((G > 0).mean()), "cos_mean": float(np.mean(G / (np.linalg.norm(I - Ir, axis=1) * np.linalg.norm(T - Tr, axis=1))))}
    json.dump(R, open(f"/home/claude/bind/results/g0_{key}.json", "w"), indent=1)
    print(key, "info", round(R["info_image"], 3), {k: round(v, 3) for k, v in R["info_text"].items()}, "group", R["group"]["prenominal"])
    print(key, round(R["twin_image"], 3), {k: round(v, 3) for k, v in R["twin_text"].items()}, flush=True)
