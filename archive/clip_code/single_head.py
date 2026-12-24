import sys, json, numpy as np, torch
import lib, synth
from bprobe import bind_probe
key = sys.argv[1]; heads = json.loads(sys.argv[2])
de = lib.DualEncoder(key); items = synth.sample(600, 0)
cp = [synth.captions(it["objs"], "prenominal") for it in items]; cs = [synth.captions(it["swap"], "prenominal") for it in items]
def knock(hs):
    def f(l, A):
        if l not in [x[0] for x in hs]: return A
        A = A.clone(); T = A.shape[-1]
        U = torch.tril(torch.ones(T, T)) if de.causal else torch.ones(T, T)
        U = U / U.sum(-1, keepdim=True)
        for (ll, h) in hs:
            if ll == l: A[:, h] = U
        return A
    return f
out = {}
for hs in ([[]] + [[h] for h in heads] if len(sys.argv) < 4 else [heads]):
    at = knock(hs) if hs else None
    y = lib.nrm(de.encode_text(cp, attn_temp=at)).numpy(); ys = lib.nrm(de.encode_text(cs, attn_temp=at)).numpy()
    r = {"probe": bind_probe(y, ys, items), "swap_dist": float(np.linalg.norm(y - ys, axis=1).mean())}
    out[str(hs)] = r; print(hs, r, flush=True)
json.dump(out, open(f"/home/claude/bind/results/single_head_{key}{sys.argv[3] if len(sys.argv) > 3 else ''}.json", "w"), indent=1)
