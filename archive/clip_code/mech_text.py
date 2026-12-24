"""Text-tower internals. Usage: python mech_text.py MODEL
(1) layer-wise binding probe at the pooled position for each linguistic frame (synthetic);
(2) per-head dependency attention (amod) on COCO captions, split by dependency distance;
(3) routing knock-out of top-k amod heads vs random heads: unimodal probe + cross-modal benchmarks."""
import sys, json, os, time
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
import lib, synth, ling
from bprobe import bind_probe
key = sys.argv[1]
de = lib.DualEncoder(key)
R = {"model": key}
N = 600
items = synth.sample(N, seed=0)
ntr = int(0.7 * N)
t0 = time.time()

def probe_acc(E):
    accs = []
    for s in synth.SN:
        X, y, idx = [], [], []
        for n, it in enumerate(items):
            for o in it["objs"]:
                if o[1] == s: X.append(E[n]); y.append(synth.CN.index(o[0])); idx.append(n)
        X, y, idx = np.stack(X), np.array(y), np.array(idx)
        tr, te = idx < ntr, idx >= ntr
        clf = LogisticRegression(max_iter=3000, C=1.0).fit(X[tr], y[tr])
        accs.append(clf.score(X[te], y[te]))
    return float(np.mean(accs))

def layer_states(caps, attn_temp=None):
    rec = {"resid": True}
    y = de.encode_text(caps, rec=rec, bs=600, attn_temp=attn_temp)
    pool = torch.cat(rec["pool"])
    # resid X: list over layers (single batch) of (B,T,D)
    Xs = rec["X"]
    out = []
    for X in Xs:
        hp = X[torch.arange(X.shape[0]), pool]
        out.append(de.m.text_model.final_layer_norm(hp).numpy())
    return out, lib.nrm(y).numpy()

# (1) layer-wise pooled-position probes per frame
R["layer_probe"] = {}
for fr in ["prenominal", "relative", "predicative", "participle"]:
    caps = [synth.captions(it["objs"], fr) for it in items]
    Ls, y = layer_states(caps)
    Lss, ys = layer_states([synth.captions(it["swap"], fr) for it in items])
    R["layer_probe"][fr] = [bind_probe(a, b, items) for a, b in zip(Ls, Lss)]
    R.setdefault("layer_swapdist", {})[fr] = [float(np.linalg.norm(a - b, axis=1).mean() / np.linalg.norm(a, axis=1).mean()) for a, b in zip(Ls, Lss)]
    print(fr, np.round(R["layer_probe"][fr], 3), f"{time.time()-t0:.0f}s", flush=True)


def char_offsets(c):
    """character span of every model token of caption c (positions match de.tokenize)."""
    cc = c.lower() if "siglip-" in key else c
    try:
        enc = de.tok(cc, return_offsets_mapping=True, truncation=True, max_length=77 if de.fam == "clip" else 64)
        return enc["offset_mapping"]
    except Exception:
        ids, _ = de.tokenize([c])
        pieces = de.tok.convert_ids_to_tokens(ids[0].tolist())
        offs, pos, low = [], 0, cc.lower()
        for p in pieces:
            q = p.replace("\u2581", "").replace("</w>", "").lower()
            if not q or p in (de.tok.pad_token, de.tok.eos_token, getattr(de.tok, "bos_token", None)):
                offs.append((0, 0)); continue
            j = low.find(q, pos)
            if j < 0: offs.append((0, 0)); continue
            offs.append((j, j + len(q))); pos = j + len(q)
        return offs

# (2) dependency attention on COCO captions
fit = json.load(open("/home/claude/bind/data/coco_fit.json"))
rng = np.random.RandomState(0)
caps = [fit[i]["caption"] for i in rng.choice(len(fit), 1500, replace=False)]
pairs = []  # (caption idx, dep word idx, head word idx, distance)
docs = [ling.NLP(c) for c in caps]
H, nL = de.T.H, de.nT
score = {"d1": np.zeros((nL, H)), "d2": np.zeros((nL, H)), "prev": np.zeros((nL, H))}
cnt = {"d1": 0, "d2": 0, "prev": 0}
for b in range(0, len(caps), 100):
    chunk = caps[b:b + 100]
    ids, pool = de.tokenize(chunk)
    rec = {"attn": True}
    de.encode_text(chunk, rec=rec, bs=100)
    A = torch.stack(rec["A"], 1).numpy()  # B, L, H, T, T
    for j, c in enumerate(chunk):
        doc = docs[b + j]
        offs = char_offsets(c)
        def tok_of(t):  # last subword token of spaCy token t
            last = None
            for k, (s, e) in enumerate(offs):
                if s < t.idx + len(t.text) and e > t.idx and e > s: last = k
            return last
        for t in doc:
            if t.dep_ == "amod" and t.head.pos_ == "NOUN" and t.i < t.head.i:
                a, n = tok_of(t), tok_of(t.head)
                if a is None or n is None or n >= A.shape[-1]: continue
                d = t.head.i - t.i
                key_ = "d1" if d == 1 else "d2"
                score[key_] += A[j, :, :, n, a]; cnt[key_] += 1
                # control: attention from noun to its immediately preceding token
                score["prev"] += A[j, :, :, n, n - 1]; cnt["prev"] += 1
for k in score: score[k] /= max(cnt[k], 1)
R["dep_attn"] = {k: score[k].tolist() for k in score}; R["dep_cnt"] = cnt
print("dep attention counts", cnt, f"{time.time()-t0:.0f}s", flush=True)

# (3) knock-out: replace attention pattern of selected heads by uniform (causal) attention
def knock(heads):
    hs = {}
    for (l, h) in heads: hs.setdefault(l, []).append(h)
    def f(l, A):
        if l not in hs: return A
        A = A.clone()
        T = A.shape[-1]
        if de.causal:
            U = torch.tril(torch.ones(T, T)); U = U / U.sum(-1, keepdim=True)
        else:
            U = torch.full((T, T), 1.0 / T)
        for h in hs[l]: A[:, h] = U
        return A
    return f

# rank heads by distance>=2 amod attention (syntax, not adjacency)
S = score["d2"]
order = np.dstack(np.unravel_index(np.argsort(-S.ravel()), S.shape))[0]
emb = np.load(f"/home/claude/bind/cache/real_{key}.npz", allow_pickle=True) if os.path.exists(f"/home/claude/bind/cache/real_{key}.npz") else None
sc_json = {s: json.load(open(f"/home/claude/bind/data/sugarcrepe/{s}.json")) for s in ["swap_att", "replace_att", "swap_obj"]}

def bench(attn_temp):
    out = {}
    if emb is None or "sc_img" not in emb: return out
    f2i = {f: i for i, f in enumerate(emb["sc_files"])}
    for s, js in sc_json.items():
        vals = list(js.values())[:300]
        I = emb["sc_img"][[f2i[v["filename"]] for v in vals]]
        P = lib.nrm(de.encode_text([v["caption"] for v in vals], attn_temp=attn_temp)).numpy()
        Ng = lib.nrm(de.encode_text([v["negative_caption"] for v in vals], attn_temp=attn_temp)).numpy()
        out[s] = float(np.mean((I * P).sum(1) > (I * Ng).sum(1)))
    return out

caps_pre = [synth.captions(it["objs"], "prenominal") for it in items]
caps_sw = [synth.captions(it["swap"], "prenominal") for it in items]
def unimodal(attn_temp):
    y = lib.nrm(de.encode_text(caps_pre, attn_temp=attn_temp)).numpy()
    ys = lib.nrm(de.encode_text(caps_sw, attn_temp=attn_temp)).numpy()
    return {"probe_final": bind_probe(y, ys, items), "swap_dist": float(np.linalg.norm(y - ys, axis=1).mean())}

R["ablation"] = {}
for k in [0, 4, 8, 16]:
    heads = [tuple(x) for x in order[:k]]
    at = knock(heads) if k else None
    r = unimodal(at); r.update(bench(at)); r["heads"] = [list(map(int, h)) for h in heads]
    R["ablation"][f"top{k}"] = r
    print("top", k, {a: b for a, b in r.items() if a != "heads"}, f"{time.time()-t0:.0f}s", flush=True)
    if k:
        rs = []
        for seed in range(2):
            rr = np.random.RandomState(seed)
            allh = [(l, h) for l in range(nL) for h in range(H)]
            hh = [allh[i] for i in rr.choice(len(allh), k, replace=False)]
            r2 = unimodal(knock(hh)); r2.update(bench(knock(hh))); rs.append(r2)
        R["ablation"][f"rand{k}"] = {a: float(np.mean([x[a] for x in rs])) for a in rs[0]}
        R["ablation"][f"rand{k}_std"] = {a: float(np.std([x[a] for x in rs])) for a in rs[0]}
        print("rand", k, R["ablation"][f"rand{k}"], flush=True)
json.dump(R, open(f"../results/mech_text_{key}.json", "w"), indent=1)
print("done", time.time() - t0)
