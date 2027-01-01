"""Reads report.md, the report that the pods wrote, and returns the tables that the paper uses. No number is copied by hand."""
import pathlib
import re

HERE = pathlib.Path(__file__).parent


def sections():
    out = {}
    for sec in re.split(r"^## ", (HERE / "report.md").read_text(), flags=re.M)[1:]:
        head, body = sec.split("\n", 1)
        m = re.match(r"Qwen3\.5-(\S+), (\S+)", head)
        if m:
            out[f"Q{m[1]} {m[2]}"] = body
    return out


def column(body, table, row, col=0):
    if table not in body:
        return None
    m = re.search(r"^\| " + re.escape(row) + r" \|(.*)$", body[body.index(table):].split("\n\n")[0], re.M)
    return float(re.findall(r"(-?\d+\.\d+)(?: \[| \||$)", m[1])[col]) if m else None


def interval(body, table, row, col=0):
    m = re.search(r"^\| " + re.escape(row) + r" \|(.*)$", body[body.index(table):].split("\n\n")[0], re.M)
    return tuple(float(x) for x in re.findall(r"(-?\d+\.\d+) \[(-?\d+\.\d+), (-?\d+\.\d+)\]", m[1])[col])


def read():
    S, out = sections(), dict(three_inputs={}, content_right={}, fading_share_logits={}, two_inputs_with_labels={}, labels={}, label_intervals={})
    for k, b in S.items():
        if "| Three inputs" in b:
            out["three_inputs"][k] = {n: [column(b, "| Three inputs", f"{w} | {c}") for w in ("first", "second", "third", "last")] for n, c in (("usual", "R1E1F1"), ("marks_off", "R0E1F1"))}
        if "| Condition" in b:
            out["content_right"][k] = {n: column(b, "| Condition", c, 2) for n, c in (("usual", "R1E1F1"), ("marks_off", "R0E1F1"), ("other_past", "unrelated input"))}
        if "| Word" in b:
            out["fading_share_logits"][k] = {n: column(b, "| Word", w, 2) for n, w in (("first_words", "primacy"), ("last_words", "recency"))}
        if "| Which input" in b:
            row = lambda c: [column(b, "| Which input", c, j) for j in (0, 1, 2)]
            out["labels"][k] = L = dict(together=row("together + labels"), apart=row("apart + labels"), one_state=row("apart + one mark + labels"), counted=row("apart + counted marks + labels"))
            out["label_intervals"][k] = [interval(b, "| Which input", c) for c in ("together + labels", "apart + labels", "apart + one mark + labels")]
            out["two_inputs_with_labels"][k] = dict(together=L["together"][0], apart=L["apart"][0], apart_one_state=L["one_state"][0])
    return out
