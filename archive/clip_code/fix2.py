"""Closed-form cross-covariance read-out (one regularised step of the linearised LABCLIP objective).
max_A  sum_n <i_n, A (t_n - t_n^-)> - (1/2a)||A - I||_F^2   =>   A = I + a * C,  C = E[i (t - t^-)^T]
Optionally restricted to the text binding subspace B (C P_B). Score: <i, normalize(A t)>.
Usage: python fix2.py MODEL"""
import sys, json, time
import numpy as np
key = sys.argv[1]
D = "/home/claude/bind/data"
z = np.load(f"/home/claude/bind/cache/real_{key}.npz", allow_pickle=True)
f2i = {f: i for i, f in enumerate(z["sc_files"])}
splits = ["add_att", "add_obj", "replace_att", "replace_obj", "replace_rel", "swap_att", "swap_obj"]
SC = {}
for s in splits:
    vals = list(json.load(open(f"{D}/sugarcrepe/{s}.json")).values())
    SC[s] = (z["sc_img"][[f2i[v["filename"]] for v in vals]], z[f"sc_{s}_pos"], z[f"sc_{s}_neg"])
PP = {s: (z["sc_img"][[f2i[f] for f in z[f"scpp_{s}_files"]]], z[f"scpp_{s}_cap2"], z[f"scpp_{s}_neg"]) for s in ["swap_att", "replace_att", "swap_obj"]}
ARO = (z["aro_img"], z["aro_pos"], z["aro_neg"])
Ifit = z["fit_img"][z["fit_cap_img"]]; Tp = z["fit_cap"]
NEG = {k: (z[f"fit_{k}"], z[f"fit_{k}_mask"]) for k in ["swap", "replace", "swap_obj", "add"]}
nimg = z["fit_img"].shape[0]
val_mask = (z["fit_cap_img"] % 5) == 0  # image-level split, 20% of images

def mk_score(A):
    def f(I, T):
        TT = T @ A.T; TT = TT / np.linalg.norm(TT, axis=1, keepdims=True)
        return (I * TT).sum(1)
    return f
def evaluate(score):
    out = {s: float(np.mean(score(I, P) > score(I, N))) for s, (I, P, N) in SC.items()}
    out.update({f"pp_{s}": float(np.mean(score(I, P) > score(I, N))) for s, (I, P, N) in PP.items()})
    I, P, N = ARO; out["aro_vga"] = float(np.mean(score(I, P) > score(I, N)))
    C, idx = z["ret_cap"][::2], z["ret_idx"][::2]; Im = z["sc_img"]
    S = np.stack([score(Im, np.repeat(C[j:j + 1], len(Im), 0)) for j in range(len(C))])
    out["ret_r1"] = float(np.mean(S.argmax(1) == idx))
    return out
def val_acc(score):
    acc = {}
    for t, (Nt, mk) in NEG.items():
        m = mk & val_mask
        acc[t] = float(np.mean(score(Ifit[m], Tp[m]) > score(Ifit[m], Nt[m])))
    # in-distribution retrieval proxy on val images: caption vs a caption of another image
    m = val_mask; perm = np.random.RandomState(0).permutation(m.sum())
    acc["other_cap"] = float(np.mean(score(Ifit[m], Tp[m]) > score(Ifit[m], Tp[m][perm])))
    return acc

CENTER = True
MU_I = Ifit.mean(0)
def cross_cov(train_mask, types, w_inbatch=1.0, rng=np.random.RandomState(0)):
    C = 0
    Ic = Ifit - MU_I if CENTER else Ifit
    for t in types:
        Nt, mk = NEG[t]; m = mk & train_mask
        C = C + Ic[m].T @ (Tp[m] - Nt[m]) / m.sum()
    # in-batch term: caption vs. caption of a random other image (keeps global alignment)
    m = np.where(train_mask)[0]; p = rng.permutation(m)
    C = C + w_inbatch * Ic[m].T @ (Tp[m] - Tp[p]) / len(m)
    return C  # C = E[i dT^T]  (rows: image dims, cols: text dims); gradient of sum <i, A dT> wrt A

def basis(M, k): return np.linalg.svd(M, full_matrices=False)[2][:k].T
ms = NEG["swap"][1]
d = Tp.shape[1]; I_d = np.eye(d)
R = {"model": key, "baseline": evaluate(mk_score(I_d))}
print("baseline", json.dumps(R["baseline"]), flush=True)
tr = ~val_mask
grid = {}
for variant in ["full", "bind16", "bind32"]:
    for types in [("swap",), ("swap", "replace"), ("swap", "replace", "swap_obj", "add")]:
        for wib in [0.0, 1.0]:
            Ct = cross_cov(tr, types, wib)
            if variant.startswith("bind"):
                r = int(variant[4:]); B = basis(Tp[ms & tr] - NEG["swap"][0][ms & tr], r)
                Ct = Ct @ (B @ B.T)  # restrict the text (input) side to the binding subspace
            nC = np.linalg.norm(Ct, 2)
            for a in [0.25, 0.5, 1, 2, 4, 8, 16]:
                A = I_d + (a / nC) * Ct
                k = f"{variant}|{'+'.join(types)}|ib{wib}|a{a}"
                grid[k] = val_acc(mk_score(A))
R["grid_val"] = grid
sel = lambda k: np.mean([grid[k][t] for t in ["swap", "replace", "swap_obj", "add", "other_cap"]])
best = max(grid, key=sel); R["selected"] = best
print("selected", best, grid[best], flush=True)
def build(k, train_mask):
    variant, types, wib, a = k.split("|"); types = tuple(types.split("+")); wib = float(wib[2:]); a = float(a[1:])
    Ct = cross_cov(train_mask, types, wib)
    if variant.startswith("bind"):
        r = int(variant[4:]); B = basis(Tp[ms & train_mask] - NEG["swap"][0][ms & train_mask], r)
        Ct = Ct @ (B @ B.T)
    return I_d + (a / np.linalg.norm(Ct, 2)) * Ct
allm = np.ones_like(val_mask)
A = build(best, allm)
R["ours"] = evaluate(mk_score(A)); print("ours", json.dumps(R["ours"]), flush=True)
for fam in ["full", "bind16", "bind32"]:
    ks = [k for k in grid if k.startswith(fam + "|")]
    b = max(ks, key=sel)
    R[f"ours_{fam}"] = {"config": b, "test": evaluate(mk_score(build(b, allm)))}
    print(fam, b, json.dumps(R[f"ours_{fam}"]["test"]), flush=True)
np.save(f"/home/claude/bind/cache/A_{key}.npy", A)

# LABCLIP-style reference (Koishigarina et al.): linear map on text, SGD with hard negatives, same fit data
import torch
torch.manual_seed(0)
A_ = torch.nn.Parameter(torch.eye(d)); opt = torch.optim.Adam([A_], lr=1e-4)
It = torch.tensor(Ifit); Tpt = torch.tensor(Tp)
Negs = {k: (torch.tensor(v[0]), torch.tensor(v[1])) for k, v in NEG.items()}
tr_idx = np.where(~val_mask)[0]
for ep in range(4):
    perm = np.random.RandomState(ep).permutation(tr_idx)
    for b in range(0, len(perm), 256):
        j = torch.tensor(perm[b:b + 256])
        nt = lambda T: torch.nn.functional.normalize(T @ A_.T, dim=-1)
        I = It[j]; P = nt(Tpt[j]); logits = [I @ P.T]
        for k, (Nt, mk) in Negs.items():
            s_ = (I * nt(Nt[j])).sum(1, keepdim=True)
            logits.append(torch.where(mk[j][:, None], s_, torch.full_like(s_, -1e4)))
        L = torch.cat(logits, 1) * 100.0
        loss = torch.nn.functional.cross_entropy(L, torch.arange(len(j))) + torch.nn.functional.cross_entropy((I @ P.T).T * 100.0, torch.arange(len(j)))
        opt.zero_grad(); loss.backward(); opt.step()
A_lab = A_.detach().numpy()
R["labclip_style"] = evaluate(mk_score(A_lab)); print("labclip", json.dumps(R["labclip_style"]), flush=True)
np.save(f"/home/claude/bind/cache/Alab_{key}.npy", A_lab)
R["center"] = CENTER
json.dump(R, open(f"/home/claude/bind/results/fix2_{key}.json", "w"), indent=1)
