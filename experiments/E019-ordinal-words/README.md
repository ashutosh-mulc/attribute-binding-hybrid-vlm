# E019: Do the words "first" and "last" still select an image after the reset?

Written 2026-12-23 before any score of the two runs it decides (E016 4B, not launched; E017 4B-Base, launched 01:27 IST,
not fetched). No new model run: a second set of rules, computed from the saved scores of those runs.

## Question
E009 to E017 score questions about the first image (arm `recall`) and about the last image (arm `pair`) separately. A
model that always answers about the first image scores 1 in one arm and 0 in the other, so one arm alone cannot tell
*following the wording* from *preferring an image*. This experiment scores both arms of the same item together.

## Measures (per item, both images present, the item's two images exchanged between the arms' rows as in E012/E014/E016)
- H_first, H_last: the contrast H toward the image the question names, in arm `recall` and arm `pair`.
- **sensitivity** = (H_first + H_last) / 2: how far the words move the answer to the named image.
- **first bias** = (H_first - H_last) / 2: preference for the first image whatever the words say.
- **both** = share of items with H_first > 0 and H_last > 0. A model with a fixed preference scores 0.

## Rules (each run separately; 95% paired bootstrap over items, 5,000 resamples, seed 2027)
| Rule | Pass |
|---|---|
| W0 the model follows the words | usual: both >= 0.60 and sensitivity CI lower > 0. If W0 fails, W1 and W2 are not applicable |
| W1 the reset removes it | reset: both <= 0.10, and abs(sensitivity) / usual sensitivity <= 0.10 with CI inside [-0.15, 0.15] |
| W2 another image's state restores it | `sw_other`: sensitivity / usual >= 0.75 with CI lower >= 0.65, and both >= usual both - 0.10 |

## Prediction
W0 to W2 pass for E016 at 4B. For 4B-Base W0 is uncertain (0.8B-Base ignores the wording on twins, both 0.02), and W1
and W2 pass if W0 does.

## Disclosure
The measures were computed post hoc on every earlier test run, and the thresholds come from them. Values (both, usual ->
reset -> other image's state): twins 4B 0.97 -> 0.00 -> 0.98; ColorSwap 4B 1.00 -> 0.01 -> 1.00; ColorSwap 0.8B 0.58 ->
0.02 -> 0.80; NaturalBench 0.8B 0.84 -> 0.01 -> 0.84; twins 0.8B and 0.8B-Base 0.02 (W0 fails). Those values are
exploratory. Only the two unseen runs, and later experiments on new items, confirm. The sensitivity / bias split was
used first in `paper_v4_math` (R battery). Validity follows the parent experiment (D17).
