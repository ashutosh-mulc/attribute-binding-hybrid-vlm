"""E024: do two natural documents depend on the inherited state too? (experiments/E024-documents/README.md)

A prompt is [chat prefix][block P][block Q][question]; a block is "<passage>\n{paragraph}\n</passage>\n" (two SQuAD
paragraphs from different articles). The question asks whether the first or the last passage mentions a phrase that occurs
in exactly one of the two. At Q's block start the DeltaNet states are edited; the attention cache never is. Conditions:
  usual       the state P left
  rw          matrices and convolution buffer <- the state after the chat prefix
  rw_rec      matrices only <- prefix state; buffer kept
  rw_conv     buffer only <- prefix state; matrices kept
  sw_passage  both <- the state after the chat prefix + another item's paragraph
Quadruple rows = the passage asked about, columns = the item's two phrases, both orders of the paragraphs. "first" in a
score key is the question about P, "last" the one about Q. Identities (first --route-n items): I24_noop (own state written
back) and I24_parts (rw_rec then rw_conv equals rw) use the same route, I24_plain (one plain forward) a different one.
"""
import argparse
import collections
import gc
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import harness as hz  # noqa: E402
from g5 import Runner  # noqa: E402
from g10 import C0, Probe, describe  # noqa: E402
from g20 import load_nb  # noqa: E402  (reads <split>.parquet under the data root)
from g21 import emb_pos, mix_part, state_of, token_ids  # noqa: E402

CONDS = ["usual", "rw", "rw_rec", "rw_conv", "sw_passage"]
WORDS = ("first", "last")
BLOCK = "<passage>\n{c}\n</passage>\n"
ASK = 'Does the {o} passage mention "{c}"? Please answer yes or no.'


def empty_quad():
    return [[np.nan, np.nan], [np.nan, np.nan]]


def one_item(H, R, P, item, other, pre, post, route):
    m = collections.defaultdict(empty_quad)
    ident = {}
    paras = [item["passage_0"], item["passage_1"]]
    phr = [item["phrase_0"], item["phrase_1"]]
    S_pas = state_of(R, *emb_pos(H, pre + token_ids(H, BLOCK.format(c=other))))
    lengths = []
    for r in (0, 1):
        p, q = r, 1 - r
        bp, bq = token_ids(H, BLOCK.format(c=paras[p])), token_ids(H, BLOCK.format(c=paras[q]))
        tails = [token_ids(H, ASK.format(o=w, c=phr[j]) + post) for w in WORDS for j in (0, 1)]
        E = [emb_pos(H, pre + bp + bq + t) for t in tails]
        s_q = len(pre) + len(bp)
        e_q = s_q + len(bq)
        lengths.append(e_q)
        S0 = R.run(None, *E[0], 0, C0)[0]
        A = R.run(None, *E[0], 0, s_q)[0]
        rw = mix_part(H, A, S0, "all")
        make = {"usual": lambda: A, "rw": lambda: rw, "rw_rec": lambda: mix_part(H, A, S0, "rec"),
                "rw_conv": lambda: mix_part(H, A, S0, "conv"), "sw_passage": lambda: mix_part(H, A, S_pas, "all")}
        for c in CONDS:
            sc = P.cont(make[c](), E, s_q, e_q)
            for j in (0, 1):
                m[f"first|{c}"][p][j] = sc[j]
                m[f"last|{c}"][q][j] = sc[2 + j]
            if route and c == "usual":
                usual = sc
        if route:
            v = P.cont(mix_part(H, A, A, "all"), E, s_q, e_q)
            ident["I24_noop"] = max(ident.get("I24_noop", 0.0), max(abs(a - b) for a, b in zip(v, usual)))
            v = P.cont(mix_part(H, mix_part(H, A, S0, "rec"), S0, "conv"), E, s_q, e_q)
            w = P.cont(rw, E, s_q, e_q)
            ident["I24_parts"] = max(ident.get("I24_parts", 0.0), max(abs(a - b) for a, b in zip(v, w)))
            emb, pos = E[0]
            plain = H._yn(H.model(inputs_embeds=emb, position_ids=pos, logits_to_keep=1, use_cache=False).logits)
            ident["I24_plain"] = max(ident.get("I24_plain", 0.0), abs(plain - usual[0]))
    return m, ident, max(lengths)


@torch.no_grad()
def run_job(H, R, job, root, out_dir, route_n):
    model, dtype, split, start, n = job
    print("JOB", job, flush=True)
    P = Probe(H, R)
    rows = load_nb(root, split)
    items = rows[start:start + n]
    assert len(items) == n, (len(items), n)
    full = H.prompt(0, "SENTINEL")
    pre, post = token_ids(H, full[:full.index("SENTINEL")]), full[full.index("SENTINEL") + len("SENTINEL"):]
    assert len(pre) == C0, pre
    S = collections.defaultdict(list)
    ident = collections.defaultdict(float)
    lengths = []
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for i, item in enumerate(items):
        other = rows[(start + i + 1) % len(rows)]["passage_0"]  # another item's first paragraph
        assert other not in (item["passage_0"], item["passage_1"])
        m, idn, length = one_item(H, R, P, item, other, pre, post, i < route_n)
        lengths.append(length)
        for k, v in m.items():
            S[k].append(v)
        for k, v in idn.items():
            ident[k] = max(ident[k], float(v))
        if i == 0:
            print("identities", dict(ident), "peak GB", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), flush=True)
        if i < 3 or i % 20 == 19:
            print(f"item {i + 1}/{n}  {time.time() - t0:.0f}s", flush=True)

    def sha(p):
        return hashlib.sha256(open(os.path.join(HERE, p), "rb").read()).hexdigest()
    res = {"model": model, "dtype": dtype, "split": split, "start": start, "n": n, "ids": [it["index"] for it in items],
           "conds": CONDS, "block": BLOCK, "ask": ASK, "tokens_before_question": lengths, "env": hz.env_info(__file__),
           "sha256": {f: sha(f) for f in ("g24.py", "g21.py", "g20.py", "g10.py", "g5.py", "harness.py")},
           "identity": dict(ident), "s_per_item": (time.time() - t0) / n,
           "finite": bool(all(np.all(np.isfinite(np.asarray(v, float))) for v in S.values())),
           "scores": {k: np.asarray(v, float).tolist() for k, v in S.items()},
           "describe": {k: describe(v) for k, v in S.items()}}
    name = f"g24_{model.split('/')[-1]}_{split}.json"
    json.dump(res, open(os.path.join(out_dir, name), "w"), indent=1, default=hz.jsonable)
    print("saved", name, "identity", res["identity"], "finite", res["finite"], "s/item", round(res["s_per_item"], 1),
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True, help="model:dtype:split:start:n, comma separated")
    ap.add_argument("--data", default="/kaggle/input")
    ap.add_argument("--route-n", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [j.split(":") for j in a.jobs.split(",")]
    H = R = None
    loaded = None
    for model, dtype, split, start, n in jobs:  # list jobs of one model together: it is loaded once
        if loaded != (model, dtype):
            H = R = None
            gc.collect()
            torch.cuda.empty_cache()
            H = hz.Harness(model, dtype, "cuda")
            R = Runner(H)
            loaded = (model, dtype)
        run_job(H, R, (model, dtype, split, int(start), int(n)), a.data, a.out, a.route_n)
    print("done", a.out, flush=True)  # gate and rules are computed locally by scripts/e024_rules.py


if __name__ == "__main__":
    main()
