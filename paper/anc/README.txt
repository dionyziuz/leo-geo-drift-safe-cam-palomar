Standalone Lean 4 + Mathlib Companion Artifact (`LeoGeoCamCore.lean`)
======================================================================

This directory contains the self-contained Lean 4 formalization of Theorems 2.1,
3.1, 4.1, and 5.1 (`Bounty.target_1` through `Bounty.target_4`), byte-identical
to `Solution.lean` in the Palomar Registry repository:
  https://github.com/dionyziuz/leo-geo-drift-safe-cam-palomar

Files bundled in this directory:
- `LeoGeoCamCore.lean` : Complete formal definitions and zero-`sorry` proofs.
- `lean-toolchain`     : Pinned Lean 4 toolchain (`leanprover/lean4:v4.35.0-rc2`,
                         matching the Palomar Registry `conjectures-validator`).
- `lakefile.toml`      : Lake package manifest declaring the Mathlib dependency.
- `lake-manifest.json` : Exact Mathlib commit pin (`065356127b1dc0016f66b7283ce0ce2c4055aa55`).

How to reproduce verification locally:
1. Ensure `elan` / `lake` is installed.
2. Inside this directory (`anc/`), fetch the prebuilt Mathlib cache and verify:
     lake exe cache get
     lake env lean -DwarningAsError=true LeoGeoCamCore.lean
3. Expected result: exit code 0, zero warnings, zero errors, zero `sorry`, and
   `#print axioms` reporting strictly `[propext, Classical.choice, Quot.sound]`
   on all four public theorems `Bounty.target_1`..`Bounty.target_4`.
