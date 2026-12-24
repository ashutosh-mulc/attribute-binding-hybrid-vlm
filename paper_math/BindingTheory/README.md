# BindingTheory

The Lean 4 and Mathlib proofs behind [the theory paper](../README.md). The toolchain is in `lean-toolchain` and the Mathlib
revision in `lake-manifest.json`.

```sh
export PATH="$HOME/.elan/bin:$PATH"   # elan installs the toolchain
lake build
lake env lean Audit.lean              # expects: non-standard axiom uses: 0
```

Checked 24 Dec 2026: the build passes, 875 declarations, 538 theorems, 0 non-standard axioms, no `sorry`.
The files are in `BindingTheory/` and are listed in [../README.md](../README.md).

The theorems are about the abstract model, not about floating-point execution of the network.
