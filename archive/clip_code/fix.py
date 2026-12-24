"""Closed-form binding read-out vs baselines. Usage: python fix.py MODEL
score(i,t) = <i,t> + beta * phi(i)^T W psi(t),  phi = U_I^T(i-mu_I), psi = U_T^T t
W from ridge on margins over COCO triples (images disjoint from SugarCrepe)."""
import sys, json, time
import numpy as np, torch
key = sys.argv[1]
D = "/home/claude/bind/data"
z = np.load(f"/home/claude/bind/cache/real_{key}.npz", allow_pickle=True)
f2i = {f: i for i, f in enumerate(z["sc_files"])}
splits = ["add_att", "add_obj", "replace_att", "replace_obj", "replace_rel", "swap_att", "swap_obj"]
SC = {}
for s in splits:
    vals = list(json.load(open(f"{D}/sugarcrepe/{s}.json")).values())
    SC[s] = (z["sc_img"][[f2i[v["filename"]] for v in vals]], z[f"sc_{s}_pos"], z[f"sc_{s}_neg"])
PP = {}
for s in ["swap_att", "replace_att", "swap_obj"]:
    PP[s] = (z["sc_img"][[f2i[f] for f in z[f"scpp_{s}_files"]]], z[f"scpp_{s}_cap2"], z[f"scpp_{s}_neg"])
ARO = (z["aro_img"], z["aro_pos"], z["aro_neg"])

Ifit = z["fit_img"][z["fit_cap_img"]]; Tp = z["fit_cap"]
NEG = {k: (z[f"fit_{k}"], z[f"fit_{k}_mask"]) for k in ["swap", "replace", "swap_obj"]}

def evaluate(score):
    out = {s: float(np.mean(score(I, P) > score(I, N))) for s, (I, P, N) in SC.items()}
    out.update({f"pp_{s}": float(np.mean(score(I, P) > score(I, N))) for s, (I, P, N) in PP.items()})
    I, P, N = ARO; out["aro_vga"] = float(np.mean(score(I, P) > score(I, N)))
    # text->image retrieval R@1 on SugarCrepe test images (sanity: global alignment preserved)
    if "ret_cap" in z:
        C, idx = z["ret_cap"], z["ret_idx"]; Im = z["sc_img"]
        S = np.stack([score(Im, np.repeat(C[j:j + 1], len(Im), 0)) for j in range(0, len(C), 4)])
        out["ret_r1"] = float(np.mean(S.argmax(1) == idx[::4]))
    return out

base = lambda I, T: (I * T).sum(1)
R = {"model": key, "baseline": evaluate(base)}
print("baseline", json.dumps(R["baseline"]))

def basis(M, k, center=False):
    if center: M = M - M.mean(0)
    return np.linalg.svd(M, full_matrices=False)[2][:k].T

ms = NEG["swap"][1]
dB = Tp[ms] - NEG["swap"][0][ms]
mu_I = Ifit.mean(0)

def fit_W(UI, UT, lam, types=("swap", "replace", "swap_obj"), weights=None):
    rows, ys = [], []
    phi = (Ifit - mu_I) @ UI
    for t in types:
        Nt, mk = NEG[t]
        dpsi = (Tp[mk] - Nt[mk]) @ UT
        X = np.einsum("ni,nj->nij", phi[mk], dpsi).reshape(mk.sum(), -1)
        w = (weights or {}).get(t, 1.0) / np.sqrt(mk.sum())
        rows.append(X * w); ys.append(np.ones(mk.sum()) * w)
    X = np.concatenate(rows); y = np.concatenate(ys)
    G = X.T @ X; G[np.diag_indices_from(G)] += lam
    w = np.linalg.solve(G, X.T @ y)
    return w.reshape(UI.shape[1], UT.shape[1])

def scorer(UI, UT, W, beta):
    def f(I, T):
        return (I * T).sum(1) + beta * np.einsum("ni,ij,nj->n", (I - mu_I) @ UI, W, T @ UT)
    return f

# model selection on a held-out split of the FIT set only (never on SugarCrepe)
nimg = z["fit_img"].shape[0]
val_img = set(range(int(0.8 * nimg), nimg))
val_mask = np.array([i in val_img for i in z["fit_cap_img"]])
def fit_val_acc(f):
    acc = {}
    for t in ["swap", "replace", "swap_obj"]:
        Nt, mk = NEG[t]; m = mk & val_mask
        acc[t] = float(np.mean(f(Ifit[m], Tp[m]) > f(Ifit[m], Nt[m])))
    return acc

R["closed_form"] = {}
t0 = time.time()
UIg = basis(z["fit_img"], 64, center=True)
for ut_name in ["bind", "pca"]:
    for r in [16, 32, 64]:
        UT = basis(dB[~val_mask[ms]], r) if ut_name == "bind" else basis(Tp, r, center=True)
        UI = UIg[:, :r]
        # refit on train part only for selection
        tr = ~val_mask
        saved = {k: v for k, v in NEG.items()}
        for lam in [1e-3, 1e-2, 1e-1]:
            # train-only fit
            global_Ifit, global_Tp = Ifit, Tp
            NEG_tr = {k: (v[0], v[1] & tr) for k, v in NEG.items()}
            NEG_bak = dict(NEG); NEG.clear(); NEG.update(NEG_tr)
            W = fit_W(UI, UT, lam)
            NEG.clear(); NEG.update(NEG_bak)
            for beta in [0.5, 1, 2, 4]:
                f = scorer(UI, UT, W, beta)
                va = fit_val_acc(f)
                R["closed_form"][f"{ut_name}_r{r}_l{lam}_b{beta}"] = {"val": va}
print("grid done", time.time() - t0, flush=True)
# select by mean val accuracy over the three negative types
best = max(R["closed_form"], key=lambda k: np.mean(list(R["closed_form"][k]["val"].values())))
R["selected"] = best
ut_name, rr, ll, bb = best.split("_"); r = int(rr[1:]); lam = float(ll[1:]); beta = float(bb[1:])
UT = basis(dB, r) if ut_name == "bind" else basis(Tp, r, center=True)
W = fit_W(UIg[:, :r], UT, lam)
R["ours"] = evaluate(scorer(UIg[:, :r], UT, W, beta))
print("selected", best, json.dumps(R["ours"]))
# also report the best 'bind' and best 'pca' configurations (val-selected within family)
for fam in ["bind", "pca"]:
    ks = [k for k in R["closed_form"] if k.startswith(fam)]
    b = max(ks, key=lambda k: np.mean(list(R["closed_form"][k]["val"].values())))
    _, rr, ll, bb = b.split("_"); r_ = int(rr[1:]); l_ = float(ll[1:]); b_ = float(bb[1:])
    UT_ = basis(dB, r_) if fam == "bind" else basis(Tp, r_, center=True)
    W_ = fit_W(UIg[:, :r_], UT_, l_)
    R[f"ours_{fam}"] = {"config": b, "test": evaluate(scorer(UIg[:, :r_], UT_, W_, b_))}
    print(fam, b, json.dumps(R[f"ours_{fam}"]["test"]))
    if fam == "bind":
        np.savez(f"/home/claude/bind/cache/W_{key}.npz", W=W_, UI=UIg[:, :r_], UT=UT_, mu=mu_I, beta=b_)

# LABCLIP-style baseline: linear map A on text embeddings, SGD with hard negatives (same data)
torch.manual_seed(0)
d = Tp.shape[1]
A = torch.nn.Parameter(torch.eye(d))
opt = torch.optim.Adam([A], lr=1e-4)
It = torch.tensor(Ifit); Tpt = torch.tensor(Tp)
Negs = {k: (torch.tensor(v[0]), torch.tensor(v[1])) for k, v in NEG.items()}
tr_idx = np.where(~val_mask)[0]
ls = 100.0
for ep in range(4):
    perm = np.random.RandomState(ep).permutation(tr_idx)
    for b in range(0, len(perm), 256):
        j = torch.tensor(perm[b:b + 256])
        nt = lambda T: torch.nn.functional.normalize(T @ A.T, dim=-1)
        I = It[j]; P = nt(Tpt[j])
        logits = [I @ P.T]  # in-batch
        for k, (Nt, mk) in Negs.items():
            n = nt(Nt[j]); s = (I * n).sum(1, keepdim=True)
            s = torch.where(mk[j][:, None], s, torch.full_like(s, -1e4))
            logits.append(s)
        L = torch.cat(logits, 1) * ls
        loss = torch.nn.functional.cross_entropy(L, torch.arange(len(j)))
        loss = loss + torch.nn.functional.cross_entropy((I @ P.T).T * ls, torch.arange(len(j)))
        opt.zero_grad(); loss.backward(); opt.step()
An = A.detach().numpy()
def lab(I, T):
    TT = T @ An.T; TT = TT / np.linalg.norm(TT, axis=1, keepdims=True)
    return (I * TT).sum(1)
R["labclip_style"] = evaluate(lab)
print("labclip", json.dumps(R["labclip_style"]))
json.dump(R, open(f"/home/claude/bind/results/fix_{key}.json", "w"), indent=1)
