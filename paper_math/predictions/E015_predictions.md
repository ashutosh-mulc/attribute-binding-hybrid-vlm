# Predictions for E015 (order swap), written before its results exist

Written 2026-12-22 ~11:50 IST by the math-paper session, while `g15.py --start 100 --n 50` was at scene 1/50
(results/qwen/E015/main/ empty; no E015 score read). Source: the theory being formalised in paper_v4_math/.

## The model of the mechanism (what is theorem, what is hypothesis)
- (Theorem, exact) Symmetric inherited states => order-blind scores => on a twin quadruple H = A = 0, so strict
  accuracy is impossible. With both images processed from the clean state (rw) the only remaining ordinal cues are
  positions and image-to-image attention; E007/E009/E012 measured H ~ 0 there, so those cues are weak.
- (Theorem, exact) Delta-rule overwrite: along keys a block writes, the state is driven to a value that does not depend
  on the inherited state (idempotent along those keys); orthogonal to them it is only decayed.
- (Hypothesis H-flag) What an image leaves is mostly a content-free flag ("an image has been read"), written by the
  generic tokens every image shares (E011/E012: any image's state works). The word "first" (and, in 0.8B, the primacy
  bias) selects the image whose block was processed WITHOUT the flag.

## Predictions (recall = question about the first image P, Q = P's twin; format U, wording W1 unless stated)
1. swap (P from S_O = flagged, Q from S0 = unflagged): "first" follows Q. Mean H < 0 with CI below 0 and pairing
   <= 0.30 (E015 verdict "state"). |mean H(swap)| >= 0.5 * mean H(usual).
2. Format L (Picture N labels), W1 and W2: the same verdict "state" (E010: labels do not rescue the rewind).
3. markP (both flagged): separation is attenuated: mean H(markP) <= 0.5 * mean H(usual). (Flag saturation; the
   residual ordinal signal can only come from decay of the prefix state, which acts as a weak counter.) Sign not
   predicted.
4. pair arm (question about the last image Q, P = Q's twin), swap without the question mask: 0.8B, whose
   "primacy" we read as a preference for the unflagged image, now answers about Q: mean H > 0, pairing >= 0.70.
   (usual: H ~ -2.3, pairing ~ 0.)
5. pair arm, rw: H ~ 0 and Yes-rate high (already known, order-blind).

Any of 1, 3, 4 failing counts against H-flag as stated (1 and 4 test it most directly).

## Addendum (written 2026-12-22 ~12:00 IST, E015 still running, no E015 score read)
6. Mirror theorem (being formalised, Hybrid.lean): if the second image cannot attend to the first, positions of the
   two image slots are tied and the question's inherited state is rewound, then "swap" on images (v, u) is the same
   computation as "sw_other" on images (u, v), so on a twin quadruple H(swap) = -H(sw_other), A(swap) = -A(sw_other),
   B(swap) = B(sw_other) exactly. E015 runs without these idealisations; the rewind result (H ~ 0 when both images
   start from the clean state) says positions and image-to-image attention carry little order, so the prediction is
   approximate: on the dev scenes shared with E011 (seeds 2100-2129), mean H(swap) close to -mean H(sw_other) = -3.19,
   specifically mean H(swap) <= -1.6 (at least half the mirror value).

## Outcome (written 2026-12-22 12:15 IST, AFTER reading E015; everything above is unchanged)
Read from results/qwen/E015/main/g15_summary.json (run finished ~12:08) with scripts/e015_gate.py writing to a scratch
path. Above-the-line text sha256 at 12:02: 83db86ca... (11:49 version: 94717617...).

| # | Prediction | Observed (0.8B, dev 2100-2149, n = 50) | Held? |
|---|---|---|---|
| 1 | swap: H < 0, CI below 0, pairing <= 0.30; abs(H) >= 0.5 H(usual) | H -3.75 [-4.38, -3.10], pairing 0.00; usual 3.75 | yes |
| 2 | format L swap: verdict "state" (W1, W2) | -1.81, -1.67, pairing 0.00 both | yes |
| 3 | markP: H <= 0.5 H(usual) | 1.53 vs 1.87 bound (usual 3.75); pairing 0.96 | yes (a large residual remains) |
| 4 | pair swap: H > 0, pairing >= 0.70 | H 2.76, pairing 1.00, strict 0.78 (usual 0.00) | yes |
| 5 | pair rw: H ~ 0 | 0.25, strict 0.06 | yes |
| 6 | mirror: on 2100-2129, mean H(swap) <= -1.6, close to -3.19 | -3.41 [-4.34, -2.55]; per-scene corr with -H(sw_other) 0.89 | yes |

Not predicted and worth noting: markP keeps 41% of the usual H with 96% pairing. A state that has read two images
still reads as "later" than one that has read one, so the mark is not a pure saturating flag: it has a graded part
(consistent with decay of the prefix state acting as a counter, Lemma on erasure; not yet tested).
