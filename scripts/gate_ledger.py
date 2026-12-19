#!/usr/bin/env python3
"""Portable gate ledger for staged experiments (needs PyYAML).

    python gate_ledger.py list   [--ledger experiments/gates.yaml]
    python gate_ledger.py check  <config.yaml> [--ledger ...]       # exit 1 if a required gate has not passed
    python gate_ledger.py set    G3 passed --evidence runs/E003/... --note "gap 0.14"
    python gate_ledger.py set    G5 waived --by human --note "deferred; notebook 2026-11-20"

A config lists `requires_gates: [G1, ...]`. It may also `extends:` other YAML files (repo-relative
paths); their `requires_gates` are not merged, because the child's list replaces the parent's,
matching the deep-merge rule used in CueKeep. Rules: passed / failed need --evidence; only
--by human may waive, and a waiver needs a --note.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import yaml

STATUSES = ("pending", "passed", "failed", "waived")
MARK = {"pending": "☐", "passed": "✓", "failed": "✗", "waived": "~"}
HEADER = "# Gate ledger. Edit with gate_ledger.py set ..., not by hand.\n"


def load(ledger: Path) -> dict:
    return (yaml.safe_load(ledger.read_text()) or {}).get("gates", {})


def required_gates(config: Path) -> list:
    raw = yaml.safe_load(config.read_text()) or {}
    if "requires_gates" in raw:
        return raw["requires_gates"] or []
    parents = raw.get("extends") or []
    for p in reversed([parents] if isinstance(parents, str) else parents):   # last parent wins
        for root in (Path.cwd(), config.parent):
            if (root / p).exists():
                found = required_gates(root / p)
                if found:
                    return found
    return []


def blocking(required: list, gates: dict) -> list:
    out = []
    for g in required:
        if g not in gates:
            out.append(f"{g}: not in the ledger")
        elif gates[g].get("status") not in ("passed", "waived"):
            out.append(f"{g} ({gates[g].get('title', '')}): {gates[g].get('status', 'pending')}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", default="experiments/gates.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    c = sub.add_parser("check")
    c.add_argument("config")
    s = sub.add_parser("set")
    s.add_argument("gate")
    s.add_argument("status", choices=STATUSES)
    s.add_argument("--evidence")
    s.add_argument("--note", default="")
    s.add_argument("--by", default="agent", choices=("agent", "human"))
    a = ap.parse_args()
    ledger = Path(a.ledger)
    gates = load(ledger)

    if a.cmd == "list":
        for gid, g in gates.items():
            st = g.get("status", "pending")
            print(f"{MARK[st]} {gid:4s} {st:8s} {g.get('title', '')}   unlocks: {', '.join(g.get('unlocks', [])) or '-'}")
            if g.get("evidence"):
                print(f"       evidence: {g['evidence']} ({g.get('decided')}, by {g.get('decided_by')}) {g.get('note', '')}")
    elif a.cmd == "check":
        b = blocking(required_gates(Path(a.config)), gates)
        if b:
            sys.exit("held by gates that have not passed:\n  " + "\n  ".join(b))
        print("clear")
    else:
        if a.gate not in gates:
            sys.exit(f"unknown gate {a.gate}; known: {sorted(gates)}")
        if a.status in ("passed", "failed") and not a.evidence:
            sys.exit(f"{a.status} needs --evidence")
        if a.status == "waived" and (a.by != "human" or not a.note.strip()):
            sys.exit("only --by human may waive, and a waiver needs --note")
        gates[a.gate].update(status=a.status, evidence=a.evidence, note=a.note, decided_by=a.by,
                             decided=date.today().isoformat())
        ledger.write_text(HEADER + yaml.safe_dump({"gates": gates}, sort_keys=False, allow_unicode=True, width=100))
        print(f"{a.gate} → {a.status}")


if __name__ == "__main__":
    main()
