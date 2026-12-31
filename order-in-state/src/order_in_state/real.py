"""Questions about real photographs and passages. Wordings follow the paper ("Does the first image show ...?").

Every order question is asked about both orders of the inputs and about both inputs, so 'Yes' is right exactly half the time
and a model that always says 'Yes' scores 50 % with an average margin of zero.
"""
from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path

from PIL import Image

from .data import ORDINALS, Item

ROOT = Path(__file__).resolve().parents[2] / "data"
KIND = dict(docci="image", clevr="image", gqa="image", squad="passage", mention="passage")
FOLDER = dict(mention="squad")     # the same SQuAD paragraphs, asked whether they mention a phrase instead of a reader's question
CUT = 96                         # tokens kept of each passage
WORDS = dict(first=("primacy", 0), earliest=("primacy", 0), earlier=("primacy", 0), former=("primacy", 0),
             last=("recency", 1), later=("recency", 1), latter=("recency", 1)) | {"most recent": ("recency", 1)}
VERB = dict(image="show", passage="answer the question")
FIXED = 8                        # held-out inputs whose states are borrowed; never asked about
YN = ("Yes", "No")


def ask(kind, word, fact, verb=None):
    verb = verb or VERB[kind]
    if word in ("former", "latter"):
        return f'Of the two {kind}s, does the {word} {verb} "{fact}"? Answer Yes or No.'
    who = {"either": f"either {kind}", "any": f"any of the {kind}s"}.get(word, f"the {word} {kind}")
    return f'Does {who} {verb} "{fact}"? Answer Yes or No.'


class Pool:
    def __init__(self, name, seed=0, tok=None, root=ROOT):
        folder = Path(root) / FOLDER.get(name, name)
        if not (folder / "items.jsonl").exists():
            raise SystemExit(f"{folder} is missing. Build it with: uv run ois prepare {folder.name}")
        self.name, self.kind, self._open = name, KIND[name], {}
        self.verb = "mention" if name == "mention" else VERB[self.kind]
        rows = [json.loads(x) for x in (folder / "items.jsonl").read_text().splitlines()]
        if self.kind == "passage":
            keep = []
            for r in rows:
                enc = tok(r["text"], add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
                if len(enc) < CUT:
                    continue
                seen = [q for q in r["questions"] if q["end"] <= enc[CUT - 1][1]]                 # the answer must be in the part that is shown
                if name == "mention":                                                            # phrases: marked answers of up to six words with a name or a number
                    seen = [q["a"] for q in seen if 4 <= len(q["a"]) and re.search("[A-Z0-9]", q["a"]) and len(q["a"].split()) <= 6 and '"' not in q["a"]]
                    r["facts"], r["low"] = list(dict.fromkeys(seen)), r["text"].lower()
                else:
                    r["facts"] = [q["q"] for q in seen]
                if r["facts"]:
                    keep.append(r)
            rows = keep
        random.Random(f"{seed}-{name}").shuffle(rows)
        self.folder, self.fixed, self.rows = folder, rows[:FIXED], rows[FIXED:]

    def show(self, r):
        """What the model sees: a picture, or a text that the runner cuts to CUT tokens."""
        if self.kind == "passage":
            return r["text"]
        if r["image"] not in self._open:
            im = Image.open(self.folder / "images" / r["image"]).convert("RGB")
            px = int(os.environ.get("OIS_PX", 0))            # length test: the same photograph with fewer or more tokens
            self._open[r["image"]] = im.resize((px, px), Image.BICUBIC) if px else im
        return self._open[r["image"]]

    def _true(self, r, fact):
        if self.name == "mention":
            return fact.lower() in r["low"]
        return fact in r["facts"] or fact in r.get("absent_check", ())

    def groups(self, n, k, seed):
        """n groups of k different inputs, each with one statement that is true of it alone. No input is used twice."""
        r, rest, out = random.Random(f"{seed}-{k}"), list(self.rows), []
        while len(out) < n and len(rest) >= k:
            g, skipped = [], []
            while rest and len(g) < k:
                x = rest.pop()
                (skipped if any(x.get("title", x["id"]) == y.get("title", y["id"]) for y in g) else g).append(x)
            rest = skipped + rest
            if len(g) < k:
                break
            facts = [[f for f in x["facts"] if not any(self._true(y, f) for y in g if y is not x)] for x in g]
            if all(facts):
                out.append([(x, r.choice(f)) for x, f in zip(g, facts)])
        if len(out) < n:
            print(f"  note: {self.name} has material for {len(out)} groups of {k}, not {n}")
        for i, g in enumerate(out):                                   # a statement about none of the inputs, for the order-free question
            other = out[(i + 1) % len(out)]
            free = [f for _, f in other if not any(self._true(x, f) for x, _ in g)]
            yield g, (free or [None])[0]

    def item(self, inputs, **kw):
        shown = [self.show(x) for x in inputs]
        return Item(images=shown, **kw) if self.kind == "image" else Item(segments=shown, cut=CUT, **kw)

    # ---- the three designs ------------------------------------------------------------------------
    def pairs(self, n, seed=0, words=None, content=True):
        out = []
        for i, (g, absent) in enumerate(self.groups(n, 2, seed)):
            c = f"{self.name}{i}"
            for flip in (0, 1):
                order = g[::-1] if flip else g
                def add(w, fam, about, fact, yes):
                    out.append(self.item([x for x, _ in order], id=f"{c}/{w}/{flip}{about}", cluster=c, question=ask(self.kind, w, fact, self.verb), answers=YN if yes else YN[::-1],
                                         meta=dict(data=self.name, lang="en", word=w, family=fam, flip=flip, about=about, yes=yes, inputs=[x["id"] for x, _ in order]), twin=f"{c}/{w}/{1 - flip}{about}"))
                for w, (fam, pos) in WORDS.items():
                    if words is None or w in words:
                        for about in (0, 1):
                            add(w, fam, about, g[about][1], order[pos][0] is g[about][0])
                if content:
                    for about in (0, 1):
                        add("either", "content", about, g[about][1], True)
                        if absent:
                            add("either", "content", f"x{about}", absent, False)
        return out

    def ranks(self, n, seed=0):
        """Three inputs in three rotations: each input takes each place once."""
        out = []
        for i, (g, _) in enumerate(self.groups(n, 3, seed + 1)):
            for rot in range(3):
                order = g[rot:] + g[:rot]
                for w, pos in dict(first=0, second=1, third=2, last=2).items():
                    for foil in (pos, *(j for j in range(3) if j != pos)):
                        for copy in range(2 if foil == pos else 1):              # two 'Yes' rows balance the two 'No' rows
                            out.append(self.item([x for x, _ in order], id=f"{self.name}{i}/{rot}/{w}/{foil}{copy}", cluster=f"{self.name}{i}", question=ask(self.kind, w, order[foil][1], self.verb),
                                                 answers=YN if foil == pos else YN[::-1], meta=dict(data=self.name, lang="en", word=w, family="rank", foil=foil, dist=abs(foil - pos))))
        return out

    def lists(self, n, seed=0, lengths=(2, 4, 8)):
        """For inputs encoded apart. Wrong statements describe a neighbour. Each question is also asked with written labels."""
        r, out = random.Random(seed + 13), []
        for N in lengths:
            for i, (g, absent) in enumerate(self.groups(n, N, seed + 2)):
                c, spots = f"{self.name}{i}", sorted({0, 1, N // 2, N - 1})
                qs = []
                for p in spots:
                    near = r.choice([j for j in (p - 1, p + 1) if 0 <= j < N])
                    qs += [("order", p, ORDINALS[p], g[p][1], True), ("order", p, ORDINALS[p], g[near][1], False)]
                p = r.choice(spots)
                qs += [("content", p, "any", g[p][1], True)] + ([("content", p, "any", absent, False)] if absent else [])
                for what, p, w, fact, yes in qs:
                    for lab in (False, True):
                        out.append(self.item([x for x, _ in g], id=f"{c}/{N}/{what}/{p}/{int(yes)}/{int(lab)}", cluster=c, question=ask(self.kind, w, fact, self.verb), answers=YN if yes else YN[::-1],
                                             meta=dict(data=self.name, kind=what, n_inputs=N, pos=p, yes=yes, labelled=lab)))
        return out

    def fixed_item(self, N, labelled=False):
        """The run whose states are borrowed: N held-out inputs and a neutral question."""
        return self.item(self.fixed[:N], id="fixed", cluster="fixed", question=ask(self.kind, "first", self.fixed[0]["facts"][0], self.verb), answers=YN, meta=dict(labelled=labelled))
