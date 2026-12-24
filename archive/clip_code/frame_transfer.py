"""Is the text-side binding code frame-invariant? cos(dT_frameA, dT_frameB) for the same scene, and transfer of a
linear map M (dT -> dI) fitted on one frame to another frame."""
import numpy as np, json, sys
import synth
out = {}
for key in sys.argv[1:]:
    z = np.load(f"/home/claude/bind/cache/g0_{key}.npz"); N = z["I_objs"].shape[0]
    I = z["I_objs"]; dI = I - z["I_swap"]
    FR = list(synth.FRAMES)
    dT = {f: z[f"T_{f}_objs"] - z[f"T_{f}_swap"] for f in FR}
    nd = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
    C = np.array([[float(np.mean(np.sum(nd(dT[a]) * nd(dT[b]), 1))) for b in FR] for a in FR])
    tr = np.random.RandomState(0).rand(N) >= 0.3; te = ~tr
    T = np.zeros((len(FR), len(FR)))
    for i, a in enumerate(FR):
        X = dT[a]; M = np.linalg.solve(X[tr].T @ X[tr] + 1e-2 * np.eye(X.shape[1]), X[tr].T @ dI[tr])
        for j, b in enumerate(FR):
            T[i, j] = float(np.mean(np.sum(I[te] * (dT[b][te] @ M), 1) > 0))
    out[key] = {"frames": FR, "text_cos": C.tolist(), "transfer_acc": T.tolist()}
    print(key); print(np.round(C, 2)); print(np.round(T, 2))
json.dump(out, open("/home/claude/bind/results/frame_transfer.json", "w"), indent=1)
