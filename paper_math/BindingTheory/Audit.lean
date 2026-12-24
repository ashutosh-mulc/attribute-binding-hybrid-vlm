import BindingTheory
open Lean Elab Command

elab "#audit_binding" : command => do
  let env ← getEnv
  let mut n := 0
  let mut bad : Array String := #[]
  let mut thms := 0
  for (name, ci) in env.constants.toList do
    let some idx := env.getModuleIdxFor? name | continue
    let mod := env.header.moduleNames[idx.toNat]!
    unless (`BindingTheory).isPrefixOf mod do continue
    if name.isInternal then continue
    n := n + 1
    if ci matches .thmInfo _ then thms := thms + 1
    let axs ← liftCoreM <| Lean.collectAxioms name
    for a in axs do
      unless a == ``propext || a == ``Classical.choice || a == ``Quot.sound do
        bad := bad.push s!"{name} uses {a}"
  logInfo m!"declarations: {n}, theorems: {thms}, non-standard axiom uses: {bad.size}\n{bad}"

#audit_binding
