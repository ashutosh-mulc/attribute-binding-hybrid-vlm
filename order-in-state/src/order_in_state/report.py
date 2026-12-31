"""Reads results/, writes report.md, summary.json and the results figures. Thresholds are fixed here, before any large run."""
from __future__ import annotations

import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .style import FULL, GREY, HEAT, INK, SEA, letter, use

COOLC, WARMC, VIOLET = "#0E8F92", "#EC4E4B", "#7B5BE0"
ROUTES = dict(read="marks", erase="overwriting", fade="fading")


def load(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()] if Path(path).exists() else []


def boot(rows, f, n=4000, seed=0):
    """Mean of f(row) with a 95 % interval from resampling whole content pairs."""
    g = defaultdict(list)
    for r in rows:
        g[r["cluster"]].append(f(r))
    if not g:
        return (math.nan,) * 3
    s, c = np.array([sum(v) for v in g.values()], float), np.array([len(v) for v in g.values()], float)
    i = np.random.default_rng(seed).integers(0, len(s), (n, len(s)))
    b = s[i].sum(1) / c[i].sum(1)
    return s.sum() / c.sum(), *np.percentile(b, [2.5, 97.5])


def boot_ratio(top, bottom, n=4000, seed=0):
    """mean margin of `top` divided by that of `bottom`, resampling the same content pairs in both."""
    keys = sorted({r["cluster"] for r in bottom})
    m = lambda rows: np.array([np.mean([r["margin"] for r in rows if r["cluster"] == k]) for k in keys])
    a, b = m(top), m(bottom)
    i = np.random.default_rng(seed).integers(0, len(keys), (n, len(keys)))
    q = a[i].mean(1) / b[i].mean(1)
    return a.mean() / b.mean(), *np.percentile(q, [2.5, 97.5])


margin, right = (lambda r: r["margin"]), (lambda r: float(r["margin"] > 0))


def shapley(value):
    """Fair split of value(all routes) - value(no routes) between the three routes."""
    out = {}
    for j, name in enumerate(ROUTES):
        tot = 0.0
        for rest in itertools.product((0, 1), repeat=2):
            on = list(rest); on.insert(j, 1); off = list(rest); off.insert(j, 0)
            w = {0: 1 / 3, 1: 1 / 6, 2: 1 / 3}[sum(rest)]
            tot += w * (value["R%dE%dF%d" % tuple(on)] - value["R%dE%dF%d" % tuple(off)])
        out[name] = tot
    return out


def analyse(d: Path):
    S, V = {}, []
    order = lambda rows: [r for r in rows if r["family"] in ("primacy", "recency")]
    R = load(d / "routes.jsonl")
    if R:
        by = defaultdict(list)
        for r in R:
            by[r["cond"]].append(r)
        base = order(by["R1E1F1"])
        S["routes"] = {c: dict(order_margin=boot(order(v), margin), order_accuracy=boot(order(v), right), content_accuracy=boot([r for r in v if r["family"] == "content"], right),
                               relative=boot_ratio(order(v), base)) for c, v in by.items()}
        a = S["routes"]["R1E1F1"]["order_accuracy"]
        V.append(("The model follows order words at all", a[1] > 0.6, f"right on {a[0]:.0%} [{a[1]:.0%}, {a[2]:.0%}] of order questions (chance 50%); if this row fails, the rows below say little"))
        full = "R0E0F0" in by
        if full:
            S["shares"] = {}
            for name, pick in dict(primacy=lambda r: r["family"] == "primacy", recency=lambda r: r["family"] == "recency", **{w: (lambda r, w=w: r["word"] == w) for w in sorted({r["word"] for r in base})}).items():
                S["shares"][name] = shapley({c: np.mean([r["margin"] for r in v if pick(r)]) for c, v in by.items() if c[0] == "R" and len(c) == 6})
            s = S["routes"]
            off, oth, tr, pos = (s[c] for c in ("R0E0F0", "unrelated input", "transplant both", "position swap"))
            drop = off["content_accuracy"][0] - s["R1E1F1"]["content_accuracy"][0]
            V.append(("Necessary", off["relative"][2] < 0.5 and drop > -0.1,
                      f"switching off all three routes leaves {off['relative'][0]:.0%} of the order signal [{off['relative'][1]:.0%}, {off['relative'][2]:.0%}]; order-free accuracy changes by {drop:+.0%}"))
            V.append(("Free of content", oth["relative"][1] > 0.75, f"starting input 2 from the state of an unrelated input keeps {oth['relative'][0]:.0%} [{oth['relative'][1]:.0%}, {oth['relative'][2]:.0%}] of the order signal"))
            V.append(("Sufficient", tr["relative"][2] < 0,
                      f"giving the model the state of the reversed order turns the signal to {tr['relative'][0]:.0%} [{tr['relative'][1]:.0%}, {tr['relative'][2]:.0%}] (-100% = full reversal)"))
            V.append(("Not positions", pos["relative"][1] > 0.5, f"swapping rotary positions instead leaves {pos['relative'][0]:.0%} [{pos['relative'][1]:.0%}, {pos['relative'][2]:.0%}]"))
    G = load(d / "gain.jsonl")
    if G:
        S["gain"] = {}
        for mode in ("natural", "fade only"):
            S["gain"][mode] = {g: boot([r for r in G if r["cond"] == f"{mode} x{g}"], margin) for g in (0.25, 0.5, 1.0, 2.0, 4.0)}
            slope = []
            for c in sorted({r["cluster"] for r in G}):
                y = [np.mean([r["margin"] for r in G if r["cluster"] == c and r["cond"] == f"{mode} x{g}"]) for g in (0.25, 0.5, 1.0, 2.0, 4.0)]
                slope.append(dict(cluster=c, v=np.polyfit([-2, -1, 0, 1, 2], y, 1)[0]))
            S["gain"][mode + " slope"] = boot(slope, lambda r: r["v"])
        nat, alone = S["gain"]["natural"][1.0], S["gain"]["fade only"][1.0]
        V.append(("The carried state alone gives no order", max(abs(alone[1]), abs(alone[2])) < 0.15 * nat[0], f"without marks and overwriting, fading alone leaves {alone[0]:.2f} nats [{alone[1]:.2f}, {alone[2]:.2f}] of {nat[0]:.2f}"))
        sl = S["gain"]["natural slope"]
        V.append(("Strength erodes order", sl[2] < 0, f"each doubling of the older memory's strength changes the order signal by {sl[0]:+.2f} nats [{sl[1]:+.2f}, {sl[2]:+.2f}]"))
    C = load(d / "clause.jsonl")
    if C:
        S["clause"] = {f"{k} | {c}": dict(accuracy=boot([r for r in C if r["clause"] == k and r["cond"] == c], right), margin=boot([r for r in C if r["clause"] == k and r["cond"] == c], margin))
                       for k in ("iconic before", "iconic after", "non-iconic before", "non-iconic after") for c in ("R1E1F1", "R0E1F1", "R1E0F0", "R0E0F0")}
        gap = {c: boot([dict(cluster=r["cluster"], v=r["margin"] * (2 if r["iconic"] else -2)) for r in C if r["cond"] == c], lambda r: r["v"]) for c in ("R1E1F1", "R0E0F0")}
        S["iconicity_gap"] = gap
        V.append(("Order of mention leaks into meaning", gap["R1E1F1"][1] > 0, f"iconic sentences beat non-iconic ones by {gap['R1E1F1'][0]:.2f} nats [{gap['R1E1F1'][1]:.2f}, {gap['R1E1F1'][2]:.2f}]"))
        V.append(("... and travels through the state", gap["R0E0F0"][0] < 0.5 * gap["R1E1F1"][0], f"with the routes off the gap is {gap['R0E0F0'][0]:.2f} [{gap['R0E0F0'][1]:.2f}, {gap['R0E0F0'][2]:.2f}]"))
    K = load(d / "rank.jsonl")
    if K:
        S["rank"] = {f"{w} | {c}": boot([r for r in K if r["word"] == w and r["cond"] == c], right) for w in ("first", "second", "third", "last") for c in ("R1E1F1", "R0E1F1", "R0E0F0")}
    L = load(d / "language.jsonl")
    if L:
        S["language"] = {}
        for lang in sorted({r["lang"] for r in L}):
            v = {c: np.mean([r["margin"] for r in L if r["lang"] == lang and r["cond"] == c]) for c in {r["cond"] for r in L}}
            S["language"][lang] = dict(shares=shapley(v), intact=v["R1E1F1"], off=v["R0E0F0"])
    P = load(d / "repair.jsonl")
    if P:
        T = lambda split, c, lab, kind=None: [r for r in P if r["split"] == split and r["cond"] == c and r["labelled"] == lab and (kind is None or r["kind"] == kind)]
        conds = sorted({r["cond"] for r in P}, reverse=True)
        best = max(conds, key=lambda c: np.mean([right(r) for r in T("tune", c, False)]))
        S["repair"] = dict(chosen=best)
        for nm, c, lab in (("intact", "E1.0F1.0", False), ("repaired", best, False), ("labels", "E1.0F1.0", True), ("labels + repair", best, True)):
            S["repair"][nm] = {k: boot(T("test", c, lab, k), right) for k in ("order", "content")}
        pair = {}
        for r in T("test", best, False) + T("test", "E1.0F1.0", False):
            pair.setdefault(r["id"], {})[r["cond"]] = r
        diff = boot([dict(cluster=v[best]["cluster"], v=right(v[best]) - right(v["E1.0F1.0"])) for v in pair.values()], lambda r: r["v"]) if best != "E1.0F1.0" else (0.0, 0.0, 0.0)
        S["repair"]["gain"] = diff
        V.append(("The theory repairs the model", diff[1] > 0, f"best setting on the tuning lists: {best}; on unseen lists it changes accuracy by {diff[0]:+.1%} [{diff[1]:+.1%}, {diff[2]:+.1%}]"))
    A = load(d / "apart.jsonl")
    if A:
        pick = lambda c, kind="order", lab=False, N=None: [r for r in A if r["cond"] == c and r["kind"] == kind and r["labelled"] == lab and (N is None or r["n_inputs"] in N)]
        conds, Ns = list(dict.fromkeys(r["cond"] for r in A)), sorted({r["n_inputs"] for r in A})
        S["apart"] = {f"{c}{' + labels' if lab else ''}": {k: {N: boot(pick(c, k, lab, [N]), right) for N in Ns} for k in ("order", "content")} for c in conds for lab in (False, True)}
        if "apart + one mark" in conds:
            def change(new, old, N, kind="order"):                     # paired by question, resampled by group of inputs
                was = {r["id"]: right(r) for r in pick(old, kind, N=N)}
                return boot([dict(cluster=r["cluster"], v=right(r) - was[r["id"]]) for r in pick(new, kind, N=N)], lambda r: r["v"])
            say = lambda t: f"{t[0]:+.0%} [{t[1]:+.0%}, {t[2]:+.0%}]"
            many = [n for n in Ns if n > 2]
            lost, kept, back = change("apart", "together", [2]), change("apart", "together", [2], "content"), change("apart + one mark", "apart", [2])
            V.append(("Inputs encoded apart lose their order, not their content", lost[2] < -0.1 and kept[0] > -0.1, f"two inputs: order accuracy {say(lost)}, content accuracy {say(kept)}"))
            V.append(("One borrowed mark brings it back", back[1] > 0, f"two inputs: order accuracy {say(back)} over encoding apart, with nothing recomputed"))
            if many:
                more = change("apart + counted marks", "apart + one mark", many)
                V.append(("Longer lists need counted marks", more[1] > 0, f"{' and '.join(map(str, many))} inputs: counted marks against one mark {say(more)}"))
    Y = load(d / "layers.jsonl")
    if Y:
        b0 = np.mean([r["margin"] for r in Y if r["cond"] == "R1E1F1"])
        S["layers"] = {int(c.split()[1]): 1 - np.mean([r["margin"] for r in Y if r["cond"] == c]) / b0 for c in {r["cond"] for r in Y} if c.startswith("layer")}
    if (d / "measure.json").exists():
        S["measure"] = json.loads((d / "measure.json").read_text())
    return S, V


# ---- figures ------------------------------------------------------------------------------------------------------
def mechanism_figure(S, path):
    use()
    H = 2.45
    fig = plt.figure(figsize=(FULL, H))
    M = S["measure"]["layers"]
    ls = sorted(map(int, M))
    grid = lambda k: np.array([np.sort(M[str(l)][k])[::-1] for l in ls])
    for i, (k, t, cm, lo, hi) in enumerate((("leak", "Overwritten", HEAT, 0, 1), ("kept", "Survives fading", SEA, 0, 1))):
        x = 0.36 + i * 0.93
        ax = fig.add_axes([x / FULL, 0.62 / H, 0.80 / FULL, 1.55 / H])
        im = ax.imshow(grid(k), cmap=cm, vmin=lo, vmax=hi, aspect="auto", interpolation="nearest")
        ax.set_yticks(range(0, len(ls), 4), [ls[j] for j in range(0, len(ls), 4)] if i == 0 else []); ax.set_xticks([])
        ax.set_xlabel("heads, sorted", labelpad=3); ax.set_title(t, fontsize=9, pad=4)
        if i == 0:
            ax.set_ylabel("layer", labelpad=1)
        cb = fig.colorbar(im, cax=fig.add_axes([x / FULL, 0.27 / H, 0.80 / FULL, 0.055 / H]), orientation="horizontal", ticks=[0, 0.5, 1]); cb.ax.set_xticklabels(["0", "0.5", "1"]); cb.outline.set_linewidth(0.4)
    ax = fig.add_axes([3.29 / FULL, 0.36 / H, 1.02 / FULL, 1.81 / H])
    rows = [("R1E1F1", "intact", INK), ("unrelated input", "unrelated past", COOLC), ("position swap", "positions swapped", GREY), ("attention cut", "attention cut", GREY), ("R0E0F0", "all routes off", VIOLET), ("transplant both", "other order's state", WARMC)]
    for i, (c, name, col) in enumerate(rows):
        m, a, b = S["routes"][c]["relative"]
        ax.barh(-i, m, color=col, height=0.62, lw=0); ax.plot([a, b], [-i, -i], color=INK, lw=1.0, solid_capstyle="butt")
    ax.axvline(0, color=INK, lw=0.6); ax.set_yticks([-i for i in range(len(rows))], [r[1] for r in rows], fontsize=8); ax.tick_params(axis="y", length=0)
    lo = min(-0.15, min(S["routes"][c]["relative"][1] for c, *_ in rows) * 1.08); hi = max(1.1, max(S["routes"][c]["relative"][2] for c, *_ in rows) * 1.05)
    ax.set_xlim(lo, hi); tk = [t for t in (-1, -0.5, 0, 0.5, 1) if lo <= t <= hi]; ax.set_xticks(tk, [f"{t:g}" for t in tk]); ax.set_xlabel("order signal", labelpad=1); ax.set_title("What carries order", fontsize=9, pad=4)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax = fig.add_axes([4.80 / FULL, 0.36 / H, 1.47 / FULL, 1.81 / H])
    for mode, col, mk in (("natural", INK, "o"), ("fade only", WARMC, "s")):
        g = S["gain"][mode]; xs = np.log2([float(k) for k in g]); y = np.array(list(g.values()))
        ax.fill_between(xs, y[:, 1], y[:, 2], color=col, alpha=0.18, lw=0); ax.plot(xs, y[:, 0], color=col, marker=mk, ms=3.8, lw=1.4, label={"natural": "all routes", "fade only": "fading only"}[mode])
    ax.axhline(0, color=INK, lw=0.6); ax.set_xticks([-2, -1, 0, 1, 2], ["¼", "½", "1", "2", "4"]); ax.set_xlabel("strength given to input 1", labelpad=1); ax.set_ylabel("order signal (nats)", labelpad=1)
    ax.set_title("Age or strength?", fontsize=9, pad=4); ax.legend(loc="best", handlelength=1.4, borderaxespad=0.2); ax.margins(x=0.05, y=0.12)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for x, l in ((0.02, "a"), (2.30, "b"), (4.45, "c")):
        letter(fig, x / FULL, 0.995, l)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    return fig


def apart_figure(S, path, title):
    """Accuracy on order questions (left) and content questions (right) as the list grows."""
    use()
    fig, axs = plt.subplots(1, 2, figsize=(FULL * 0.62, 2.0), sharey=True, gridspec_kw=dict(wspace=0.08))
    look = [("together", "read together", INK, "o", "-"), ("together + labels", "together, labels", GREY, "D", ":"), ("apart + counted marks", "apart, counted marks", VIOLET, "s", "-"),
            ("apart + one mark", "apart, one mark", COOLC, "^", "-"), ("apart", "apart", WARMC, "v", "-")]
    for ax, k, t in zip(axs, ("order", "content"), ("Which input?", "Any input?")):
        for j, (c, name, col, mk, ls) in enumerate(look):
            if c not in S["apart"]:
                continue
            v = S["apart"][c][k]; x = np.arange(len(v)) + (j - 2) * 0.05; y = np.array(list(v.values()))
            ax.vlines(x, y[:, 1], y[:, 2], color=col, lw=1, alpha=0.5); ax.plot(x, y[:, 0], color=col, marker=mk, ms=4, lw=1.4, ls=ls, label=name)
        ax.axhline(0.5, color=GREY, lw=0.7, ls=(0, (4, 3))); ax.set_xticks(range(len(v)), v.keys()); ax.set_xlabel(f"number of {title}"); ax.set_title(t, fontsize=9, pad=4); ax.margins(x=0.08); ax.set_ylim(0, 1.03)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100"]); axs[0].set_ylabel("right answers (%)")
    axs[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), handlelength=1.8)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    return fig


def build(results="results", preset="full"):
    root = Path(results)
    lines, everything = ["# Order in the state: results", ""], {}
    for d in sorted(root.glob(f"*/{preset}/*/")):
        model = f"{d.parent.parent.name}, {d.name}"
        S, V = analyse(d)
        everything[model] = S
        lines += [f"## {model}", "", "| Claim | Holds? | Evidence |", "|---|---|---|"] + [f"| {n} | {'yes' if ok else '**NO**'} | {t} |" for n, ok, t in V] + [""]
        f = lambda t: f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"
        if "routes" in S:
            lines += ["| Condition | Order margin | Order accuracy | Order-free accuracy | Share of intact |", "|---|---|---|---|---|"] + [
                f"| {c} | {f(v['order_margin'])} | {f(v['order_accuracy'])} | {f(v['content_accuracy'])} | {f(v['relative'])} |" for c, v in S["routes"].items()] + [""]
        if "shares" in S:
            lines += ["| Word | Marks | Overwriting | Fading |", "|---|---|---|---|"] + [f"| {w} | {v['read']:.2f} | {v['erase']:.2f} | {v['fade']:.2f} |" for w, v in S["shares"].items()] + [""]
        if "clause" in S:
            lines += ["| Clause and condition | Accuracy | Margin |", "|---|---|---|"] + [f"| {k} | {f(v['accuracy'])} | {f(v['margin'])} |" for k, v in S["clause"].items()] + [""]
        if "rank" in S:
            lines += ["| Three inputs | Accuracy |", "|---|---|"] + [f"| {k} | {f(v)} |" for k, v in S["rank"].items()] + [""]
        if "language" in S:
            lines += ["| Language | Intact | Routes off | Marks | Overwriting | Fading |", "|---|---|---|---|---|---|"] + [
                f"| {k} | {v['intact']:.2f} | {v['off']:.2f} | {v['shares']['read']:.2f} | {v['shares']['erase']:.2f} | {v['shares']['fade']:.2f} |" for k, v in S["language"].items()] + [""]
        if "repair" in S:
            lines += ["| Repair (unseen lists) | Order accuracy | Order-free accuracy |", "|---|---|---|"] + [f"| {k} | {f(v['order'])} | {f(v['content'])} |" for k, v in S["repair"].items() if isinstance(v, dict)] + [""]
        if "apart" in S:
            for k, t in dict(order="Which input", content="Any input").items():
                Ns = list(next(iter(S["apart"].values()))[k])
                lines += [f"| {t}: accuracy by number of inputs | " + " | ".join(map(str, Ns)) + " |", "|---" * (len(Ns) + 1) + "|"] + [f"| {c} | " + " | ".join(f(v[k][N]) for N in Ns) + " |" for c, v in S["apart"].items()] + [""]
        (root / "figures").mkdir(exist_ok=True)
        slug = model.replace(", ", "_")
        if "apart" in S:
            apart_figure(S, root / "figures" / f"apart_{slug}.pdf", "passages" if d.name == "squad" else "images"); plt.close("all")
        if {"measure", "gain", "routes"} <= S.keys() and "R0E0F0" in S["routes"]:
            mechanism_figure(S, root / "figures" / f"mechanism_{slug}.pdf"); plt.close("all")
    (root / "report.md").write_text("\n".join(lines))
    (root / "summary.json").write_text(json.dumps(everything, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    print("\n".join(lines))
