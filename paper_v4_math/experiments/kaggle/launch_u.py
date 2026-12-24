"""U battery on Kaggle: the 2B repair, fit seed 0 (registered) and fit seed 1 (descriptive), one T4 each.

  uv run -q --no-project --with pyyaml python paper_v4_math/experiments/kaggle/launch_u.py push|status|fetch smoke|main
"""
import sys

import launch as L
import launch_s as LS

U = "paper_v4_math/experiments/u_repair.py"


def jobs(smoke):
    s = ["--smoke"] if smoke else []
    return [[("U2s0", U, ["--fit-seed", "0", *s])], [("U2s1", U, ["--fit-seed", "1", *s])]]


LS.jobs = jobs
LS.SLUGS = {"smoke": "ab-math-u-smoke", "main": "ab-math-u-main"}
L.EXTRA = ["paper_v4_math/experiments/" + f for f in
           ("u_repair.py", "u_rules.py", "s_battery.py", "s_rules.py", "s_theta.json", "r_battery.py", "r_repair.py",
            "README.md")]

if __name__ == "__main__":
    cmd, plan = sys.argv[1:3]
    L.SLUG = LS.SLUGS[plan]
    {"push": lambda: LS.push(plan), "status": L.status, "fetch": lambda: LS.fetch(plan)}[cmd]()
