"""The code that computes results is frozen until the paper is submitted (1 January 2027). If this fails, a file that can change a number was edited.
Undo the edit. digest.py only reads results and is not in the list, its numbers are fixed by test_digest.py."""
import hashlib, pathlib

FILES = ("cache", "cached", "combos", "data", "experiments", "gdn", "locate", "model", "real", "report", "theory")
WANT = "b01b94301650dce6f3b4500312bffcf4"


def fingerprint():
    src = pathlib.Path(__file__).resolve().parents[1] / "src/order_in_state"
    return hashlib.md5(b"".join((src / f"{f}.py").read_bytes() for f in FILES)).hexdigest()


def test_the_computing_code_is_frozen():
    assert fingerprint() == WANT
