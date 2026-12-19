import numpy as np, json, sys, os
out = {}
for key in sys.argv[1:]:
    z = np.load(f"/home/claude/bind/cache/g0_{key}.npz"); I = z["I_objs"]
    r = {}
    for nm, p in [("labclip", f"/home/claude/bind/cache/Alab_{key}.npy"), ("closed", f"/home/claude/bind/cache/A_{key}.npy")]:
        if not os.path.exists(p): continue
        A = np.load(p)
        f = lambda T: (lambda U: U / np.linalg.norm(U, axis=1, keepdims=True))(T @ A.T)
        r[nm] = {fr: float(np.mean((I * f(z[f"T_{fr}_objs"])).sum(1) > (I * f(z[f"T_{fr}_swap"])).sum(1))) for fr in ["prenominal", "relative", "predicative"]}
        dT = f(z["T_prenominal_objs"]) - f(z["T_prenominal_swap"]); dI = I - z["I_swap"]
        r[nm]["pair_cos"] = float(np.mean(np.sum(dT * dI, 1) / np.linalg.norm(dT, axis=1) / np.linalg.norm(dI, axis=1)))
    out[key] = r; print(key, r)
json.dump(out, open("/home/claude/bind/results/transfer_syn.json", "w"), indent=1)
