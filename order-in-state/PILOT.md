# Fast pilot on a CPU, Qwen3.5-0.8B in bfloat16

It checks that the code runs and that the effects point the right way. The counts are far too small for a paper.

## DOCCI, two photographs, encoded together or apart

| Condition | Order questions right | Order signal (nats) | Content questions right |
|---|---|---|---|
| together | 14/16 | +2.34 | 7/8 |
| apart | 8/16 | +0.02 | 8/8 |
| apart + one mark | 14/16 | +2.12 | 8/8 |
| apart + counted marks | 14/16 | +2.12 | 8/8 |
| apart, last state only | 8/16 | -0.09 | 8/8 |
| apart, last state only + one mark | 15/16 | +2.35 | 8/8 |

## DOCCI, routes (4 order questions about 1 pair)

| Condition | Order questions right | Order signal (nats) | Content questions right |
|---|---|---|---|
| R1E1F1 | 4/4 | +2.28 | 0/4 |
| R1E1F0 | 4/4 | +2.19 | 1/4 |
| R1E0F1 | 4/4 | +2.34 | 3/4 |
| R1E0F0 | 4/4 | +1.87 | 4/4 |
| R0E1F1 | 2/4 | -0.25 | 4/4 |
| R0E1F0 | 2/4 | -0.12 | 4/4 |
| R0E0F1 | 2/4 | -0.25 | 3/4 |
| R0E0F0 | 2/4 | +0.00 | 4/4 |
| unrelated input | 4/4 | +2.44 | 1/4 |
| position swap | 4/4 | +2.31 | 1/4 |
| attention cut | 4/4 | +2.06 | 2/4 |
| attention cut + routes off | 2/4 | +0.03 | 4/4 |
| transplant marks | 1/4 | -1.97 | 2/4 |
| transplant carried state | 4/4 | +2.00 | 1/4 |
| transplant both | 0/4 | -2.22 | 2/4 |

## SQuAD, two passages, encoded together or apart

| Condition | Order questions right | Order signal (nats) | Content questions right |
|---|---|---|---|
| together | 12/20 | +0.46 | 10/10 |
| apart | 10/20 | +0.04 | 10/10 |
| apart + one mark | 11/20 | +0.32 | 10/10 |
| apart + counted marks | 11/20 | +0.32 | 10/10 |
| apart, last state only | 9/20 | +0.04 | 9/10 |
| apart, last state only + one mark | 10/20 | +0.26 | 9/10 |

## SQuAD, routes (24 order questions about 3 pairs)

| Condition | Order questions right | Order signal (nats) | Content questions right |
|---|---|---|---|
| R1E1F1 | 15/24 | +0.38 | 23/24 |
| R1E1F0 | 13/24 | +0.24 | 23/24 |
| R1E0F1 | 13/24 | +0.44 | 23/24 |
| R1E0F0 | 13/24 | +0.23 | 21/24 |
| R0E1F1 | 11/24 | +0.22 | 22/24 |
| R0E1F0 | 11/24 | +0.12 | 22/24 |
| R0E0F1 | 11/24 | +0.16 | 22/24 |
| R0E0F0 | 12/24 | +0.09 | 22/24 |
| unrelated input | 13/24 | +0.30 | 23/24 |
| position swap | 14/24 | +0.38 | 23/24 |
| attention cut | 13/24 | +0.32 | 23/24 |
| attention cut + routes off | 12/24 | +0.05 | 22/24 |
| transplant marks | 10/24 | -0.04 | 22/24 |
| transplant carried state | 16/24 | +0.15 | 22/24 |
| transplant both | 10/24 | -0.39 | 23/24 |

Also run once without error: `measure` (identity error 9e-16), `gain`, part of `rank`, and part of a four-photograph `apart` list. Not run on real data: `layers`, eight-input lists, any other model, any GPU.
