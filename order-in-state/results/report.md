# Order in the state: results

## Olmo-Hybrid-Instruct-DPO-7B, mention

| Claim | Holds? | Evidence |
|---|---|---|

## Olmo-Hybrid-Instruct-DPO-7B, squad

| Claim | Holds? | Evidence |
|---|---|---|

## Qwen3-VL-4B-Instruct, docci

| Claim | Holds? | Evidence |
|---|---|---|
| The model follows order words at all | yes | right on 82% [80%, 84%] of order questions (chance 50%); if this row fails, the rows below say little |

| Condition | Order margin | Order accuracy | Order-free accuracy | Share of intact |
|---|---|---|---|---|
| R1E1F1 | 9.03 [8.65, 9.41] | 0.82 [0.80, 0.84] | 0.79 [0.77, 0.81] | 1.00 [1.00, 1.00] |
| position swap | 6.19 [5.89, 6.48] | 0.83 [0.81, 0.85] | 0.87 [0.85, 0.89] | 0.69 [0.67, 0.70] |

| Which input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 0.82 [0.79, 0.86] | 0.80 [0.78, 0.83] | 0.80 [0.77, 0.83] |
| together + labels | 0.86 [0.82, 0.89] | 0.83 [0.81, 0.86] | 0.86 [0.84, 0.89] |
| apart | 0.49 [0.47, 0.51] | 0.49 [0.47, 0.50] | 0.50 [0.48, 0.52] |
| apart + labels | 0.59 [0.56, 0.62] | 0.51 [0.49, 0.53] | 0.50 [0.49, 0.52] |

| Any input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 0.85 [0.81, 0.90] | 0.84 [0.80, 0.89] | 0.84 [0.80, 0.89] |
| together + labels | 0.93 [0.90, 0.96] | 0.90 [0.85, 0.94] | 0.86 [0.81, 0.91] |
| apart | 0.77 [0.72, 0.81] | 0.65 [0.60, 0.69] | 0.55 [0.53, 0.58] |
| apart + labels | 0.78 [0.72, 0.82] | 0.64 [0.59, 0.68] | 0.56 [0.53, 0.59] |

## Qwen3-VL-4B-Instruct, mention

| Claim | Holds? | Evidence |
|---|---|---|
| The model follows order words at all | yes | right on 79% [78%, 80%] of order questions (chance 50%); if this row fails, the rows below say little |

| Condition | Order margin | Order accuracy | Order-free accuracy | Share of intact |
|---|---|---|---|---|
| R1E1F1 | 10.27 [9.95, 10.59] | 0.79 [0.78, 0.80] | 1.00 [0.99, 1.00] | 1.00 [1.00, 1.00] |

| Which input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 0.87 [0.84, 0.90] | 0.62 [0.60, 0.64] | 0.56 [0.54, 0.57] |
| together + labels | 1.00 [1.00, 1.00] | 0.98 [0.97, 0.99] | 0.95 [0.94, 0.97] |
| apart | 0.52 [0.48, 0.56] | 0.51 [0.49, 0.52] | 0.52 [0.49, 0.55] |
| apart + labels | 0.56 [0.54, 0.59] | 0.54 [0.52, 0.56] | 0.54 [0.51, 0.57] |

| Any input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.99 [0.98, 1.00] |
| together + labels | 0.99 [0.98, 1.00] | 1.00 [1.00, 1.00] | 0.99 [0.98, 1.00] |
| apart | 1.00 [1.00, 1.00] | 0.98 [0.96, 1.00] | 0.98 [0.96, 1.00] |
| apart + labels | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.98 [0.96, 0.99] |

## Qwen3-VL-4B-Instruct, squad

| Claim | Holds? | Evidence |
|---|---|---|
| The model follows order words at all | yes | right on 69% [68%, 70%] of order questions (chance 50%); if this row fails, the rows below say little |

| Condition | Order margin | Order accuracy | Order-free accuracy | Share of intact |
|---|---|---|---|---|
| R1E1F1 | 5.00 [4.77, 5.25] | 0.69 [0.68, 0.70] | 0.93 [0.91, 0.94] | 1.00 [1.00, 1.00] |
| position swap | 1.15 [1.04, 1.27] | 0.55 [0.54, 0.56] | 0.91 [0.89, 0.93] | 0.23 [0.21, 0.25] |

| Which input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 0.76 [0.73, 0.79] | 0.59 [0.56, 0.61] | 0.54 [0.52, 0.56] |
| together + labels | 0.91 [0.88, 0.93] | 0.87 [0.84, 0.89] | 0.85 [0.82, 0.87] |
| apart | 0.52 [0.49, 0.54] | 0.50 [0.48, 0.52] | 0.51 [0.48, 0.54] |
| apart + labels | 0.54 [0.52, 0.56] | 0.52 [0.49, 0.54] | 0.55 [0.52, 0.57] |

| Any input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 0.95 [0.92, 0.98] | 0.92 [0.88, 0.95] | 0.94 [0.90, 0.96] |
| together + labels | 0.95 [0.92, 0.98] | 0.92 [0.88, 0.95] | 0.93 [0.90, 0.96] |
| apart | 0.95 [0.92, 0.98] | 0.83 [0.79, 0.88] | 0.83 [0.79, 0.88] |
| apart + labels | 0.94 [0.92, 0.97] | 0.85 [0.81, 0.90] | 0.85 [0.81, 0.90] |

## Qwen3.5-0.8B, docci

| Claim | Holds? | Evidence |
|---|---|---|
| The model follows order words at all | yes | right on 72% [70%, 74%] of order questions (chance 50%); if this row fails, the rows below say little |
| Necessary | yes | switching off all three routes leaves -0% of the order signal [-1%, -0%]; order-free accuracy changes by +17% |
| Free of content | yes | starting input 2 from the state of an unrelated input keeps 99% [99%, 100%] of the order signal |
| Sufficient | yes | giving the model the state of the reversed order turns the signal to -96% [-97%, -95%] (-100% = full reversal) |
| Not positions | yes | swapping rotary positions instead leaves 101% [101%, 101%] |
| The carried state alone gives no order | yes | without marks and overwriting, fading alone leaves -0.08 nats [-0.09, -0.07] of 1.48 |
| Strength erodes order | yes | each doubling of the older memory's strength changes the order signal by -0.08 nats [-0.09, -0.07] |
| Inputs encoded apart lose their order, not their content | yes | two inputs: order accuracy -24% [-28%, -21%], content accuracy +26% [+21%, +31%] |
| One borrowed mark brings it back | yes | two inputs: order accuracy +26% [+22%, +30%] over encoding apart, with nothing recomputed |
| Longer lists need counted marks | yes | 4 and 8 inputs: counted marks against one mark +5% [+4%, +6%] |

| Condition | Order margin | Order accuracy | Order-free accuracy | Share of intact |
|---|---|---|---|---|
| R1E1F1 | 1.19 [1.14, 1.24] | 0.72 [0.70, 0.74] | 0.57 [0.56, 0.58] | 1.00 [1.00, 1.00] |
| R1E1F0 | 1.15 [1.10, 1.20] | 0.71 [0.70, 0.73] | 0.60 [0.59, 0.62] | 0.96 [0.96, 0.97] |
| R1E0F1 | 1.30 [1.24, 1.36] | 0.76 [0.74, 0.78] | 0.66 [0.64, 0.68] | 1.09 [1.08, 1.11] |
| R1E0F0 | 1.05 [1.00, 1.10] | 0.73 [0.71, 0.75] | 0.71 [0.69, 0.73] | 0.88 [0.86, 0.90] |
| R0E1F1 | -0.01 [-0.02, -0.01] | 0.49 [0.48, 0.49] | 0.80 [0.78, 0.82] | -0.01 [-0.01, -0.01] |
| R0E1F0 | -0.00 [-0.00, 0.00] | 0.49 [0.49, 0.50] | 0.82 [0.80, 0.84] | -0.00 [-0.00, 0.00] |
| R0E0F1 | -0.01 [-0.01, -0.01] | 0.49 [0.49, 0.50] | 0.73 [0.71, 0.75] | -0.01 [-0.01, -0.01] |
| R0E0F0 | -0.01 [-0.01, -0.00] | 0.49 [0.49, 0.49] | 0.74 [0.71, 0.76] | -0.00 [-0.01, -0.00] |
| unrelated input | 1.19 [1.14, 1.23] | 0.72 [0.70, 0.74] | 0.57 [0.56, 0.58] | 0.99 [0.99, 1.00] |
| position swap | 1.20 [1.15, 1.25] | 0.72 [0.71, 0.74] | 0.58 [0.56, 0.59] | 1.01 [1.01, 1.01] |
| attention cut | 1.04 [1.00, 1.09] | 0.71 [0.70, 0.73] | 0.60 [0.58, 0.61] | 0.87 [0.86, 0.89] |
| attention cut + routes off | -0.00 [-0.00, 0.00] | 0.49 [0.48, 0.49] | 0.75 [0.73, 0.78] | -0.00 [-0.00, 0.00] |
| transplant marks | -0.87 [-0.91, -0.83] | 0.34 [0.33, 0.35] | 0.64 [0.62, 0.65] | -0.73 [-0.75, -0.72] |
| transplant carried state | 1.10 [1.05, 1.14] | 0.70 [0.69, 0.72] | 0.58 [0.56, 0.59] | 0.92 [0.91, 0.93] |
| transplant both | -1.14 [-1.19, -1.10] | 0.26 [0.24, 0.28] | 0.59 [0.58, 0.61] | -0.96 [-0.97, -0.95] |

| Word | Marks | Overwriting | Fading |
|---|---|---|---|
| primacy | 1.75 | 0.07 | -0.22 |
| recency | 0.58 | -0.11 | 0.32 |
| earlier | 1.56 | 0.06 | -0.24 |
| earliest | 1.31 | 0.08 | -0.21 |
| first | 2.30 | 0.03 | -0.27 |
| former | 1.82 | 0.12 | -0.15 |
| last | 0.74 | -0.15 | 0.36 |
| later | 0.74 | -0.11 | 0.37 |
| latter | 0.72 | -0.03 | 0.27 |
| most recent | 0.12 | -0.16 | 0.29 |

| Three inputs | Accuracy |
|---|---|
| first | R1E1F1 | 0.74 [0.70, 0.78] |
| first | R0E1F1 | 0.39 [0.37, 0.41] |
| first | R0E0F0 | 0.41 [0.38, 0.44] |
| second | R1E1F1 | 0.56 [0.54, 0.58] |
| second | R0E1F1 | 0.47 [0.45, 0.50] |
| second | R0E0F0 | 0.50 [0.48, 0.52] |
| third | R1E1F1 | 0.70 [0.66, 0.74] |
| third | R0E1F1 | 0.59 [0.57, 0.61] |
| third | R0E0F0 | 0.55 [0.53, 0.57] |
| last | R1E1F1 | 0.63 [0.60, 0.67] |
| last | R0E1F1 | 0.60 [0.57, 0.62] |
| last | R0E0F0 | 0.56 [0.54, 0.58] |

| Which input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 0.73 [0.70, 0.77] | 0.63 [0.61, 0.65] | 0.58 [0.56, 0.60] |
| together + labels | 0.76 [0.72, 0.79] | 0.66 [0.64, 0.69] | 0.60 [0.58, 0.62] |
| apart | 0.49 [0.47, 0.51] | 0.49 [0.47, 0.51] | 0.52 [0.49, 0.54] |
| apart + labels | 0.54 [0.52, 0.56] | 0.52 [0.50, 0.54] | 0.52 [0.50, 0.54] |
| apart + one mark | 0.75 [0.71, 0.78] | 0.54 [0.53, 0.56] | 0.53 [0.52, 0.54] |
| apart + one mark + labels | 0.75 [0.71, 0.78] | 0.63 [0.60, 0.65] | 0.57 [0.56, 0.60] |
| apart + counted marks | 0.75 [0.71, 0.78] | 0.60 [0.58, 0.62] | 0.57 [0.55, 0.60] |
| apart + counted marks + labels | 0.75 [0.71, 0.78] | 0.66 [0.63, 0.68] | 0.59 [0.57, 0.61] |
| apart, last state only | 0.47 [0.46, 0.49] | 0.51 [0.49, 0.53] | 0.54 [0.53, 0.56] |
| apart, last state only + labels | 0.52 [0.50, 0.53] | 0.53 [0.51, 0.55] | 0.53 [0.51, 0.55] |
| apart, last state only + one mark | 0.75 [0.71, 0.78] | 0.55 [0.54, 0.57] | 0.54 [0.53, 0.56] |
| apart, last state only + one mark + labels | 0.75 [0.71, 0.79] | 0.64 [0.61, 0.66] | 0.58 [0.56, 0.60] |

| Any input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 0.60 [0.56, 0.64] | 0.56 [0.54, 0.60] | 0.55 [0.52, 0.57] |
| together + labels | 0.71 [0.67, 0.77] | 0.60 [0.56, 0.65] | 0.56 [0.53, 0.59] |
| apart | 0.86 [0.81, 0.90] | 0.74 [0.69, 0.79] | 0.66 [0.60, 0.70] |
| apart + labels | 0.81 [0.77, 0.86] | 0.71 [0.66, 0.76] | 0.64 [0.59, 0.69] |
| apart + one mark | 0.65 [0.60, 0.69] | 0.52 [0.51, 0.54] | 0.51 [0.50, 0.52] |
| apart + one mark + labels | 0.71 [0.66, 0.76] | 0.58 [0.55, 0.62] | 0.54 [0.51, 0.57] |
| apart + counted marks | 0.65 [0.60, 0.69] | 0.56 [0.54, 0.60] | 0.52 [0.51, 0.54] |
| apart + counted marks + labels | 0.71 [0.66, 0.76] | 0.60 [0.56, 0.64] | 0.55 [0.53, 0.58] |
| apart, last state only | 0.80 [0.75, 0.84] | 0.69 [0.65, 0.74] | 0.67 [0.62, 0.71] |
| apart, last state only + labels | 0.76 [0.71, 0.81] | 0.72 [0.67, 0.77] | 0.69 [0.64, 0.73] |
| apart, last state only + one mark | 0.65 [0.60, 0.69] | 0.53 [0.51, 0.56] | 0.51 [0.50, 0.53] |
| apart, last state only + one mark + labels | 0.70 [0.66, 0.76] | 0.59 [0.56, 0.63] | 0.55 [0.52, 0.58] |

## Qwen3.5-0.8B, mention

| Claim | Holds? | Evidence |
|---|---|---|

## Qwen3.5-0.8B, squad

| Claim | Holds? | Evidence |
|---|---|---|
| The model follows order words at all | **NO** | right on 52% [52%, 53%] of order questions (chance 50%); if this row fails, the rows below say little |
| Necessary | yes | switching off all three routes leaves 9% of the order signal [7%, 12%]; order-free accuracy changes by -5% |
| Free of content | yes | starting input 2 from the state of an unrelated input keeps 99% [95%, 103%] of the order signal |
| Sufficient | yes | giving the model the state of the reversed order turns the signal to -89% [-92%, -87%] (-100% = full reversal) |
| Not positions | yes | swapping rotary positions instead leaves 97% [95%, 99%] |
| The carried state alone gives no order | **NO** | without marks and overwriting, fading alone leaves 0.08 nats [0.07, 0.10] of 0.32 |
| Strength erodes order | yes | each doubling of the older memory's strength changes the order signal by -0.07 nats [-0.08, -0.06] |
| Inputs encoded apart lose their order, not their content | **NO** | two inputs: order accuracy -10% [-13%, -6%], content accuracy -4% [-7%, -1%] |
| One borrowed mark brings it back | yes | two inputs: order accuracy +5% [+2%, +8%] over encoding apart, with nothing recomputed |
| Longer lists need counted marks | **NO** | 4 and 8 inputs: counted marks against one mark -0% [-2%, +2%] |

| Condition | Order margin | Order accuracy | Order-free accuracy | Share of intact |
|---|---|---|---|---|
| R1E1F1 | 0.17 [0.16, 0.18] | 0.52 [0.52, 0.53] | 0.82 [0.79, 0.84] | 1.00 [1.00, 1.00] |
| R1E1F0 | 0.13 [0.12, 0.14] | 0.52 [0.51, 0.53] | 0.78 [0.76, 0.81] | 0.75 [0.72, 0.78] |
| R1E0F1 | 0.19 [0.18, 0.20] | 0.53 [0.52, 0.53] | 0.83 [0.81, 0.85] | 1.11 [1.07, 1.15] |
| R1E0F0 | 0.09 [0.08, 0.09] | 0.51 [0.50, 0.51] | 0.76 [0.74, 0.78] | 0.50 [0.45, 0.54] |
| R0E1F1 | 0.04 [0.03, 0.05] | 0.49 [0.48, 0.50] | 0.79 [0.77, 0.82] | 0.25 [0.20, 0.29] |
| R0E1F0 | 0.02 [0.01, 0.02] | 0.48 [0.48, 0.49] | 0.80 [0.77, 0.82] | 0.10 [0.07, 0.13] |
| R0E0F1 | 0.04 [0.03, 0.05] | 0.49 [0.48, 0.49] | 0.80 [0.78, 0.82] | 0.23 [0.19, 0.27] |
| R0E0F0 | 0.02 [0.01, 0.02] | 0.48 [0.47, 0.48] | 0.77 [0.74, 0.79] | 0.09 [0.07, 0.12] |
| unrelated input | 0.17 [0.16, 0.18] | 0.53 [0.52, 0.54] | 0.82 [0.80, 0.84] | 0.99 [0.95, 1.03] |
| position swap | 0.17 [0.15, 0.18] | 0.52 [0.52, 0.53] | 0.82 [0.80, 0.84] | 0.97 [0.95, 0.99] |
| attention cut | 0.14 [0.13, 0.15] | 0.52 [0.51, 0.52] | 0.82 [0.79, 0.84] | 0.82 [0.80, 0.85] |
| attention cut + routes off | 0.01 [0.01, 0.01] | 0.48 [0.48, 0.49] | 0.76 [0.74, 0.78] | 0.05 [0.03, 0.07] |
| transplant marks | -0.05 [-0.06, -0.04] | 0.47 [0.46, 0.47] | 0.80 [0.77, 0.81] | -0.30 [-0.35, -0.24] |
| transplant carried state | 0.06 [0.05, 0.07] | 0.51 [0.50, 0.51] | 0.79 [0.77, 0.81] | 0.36 [0.30, 0.42] |
| transplant both | -0.15 [-0.16, -0.14] | 0.45 [0.44, 0.45] | 0.82 [0.80, 0.85] | -0.89 [-0.92, -0.87] |

| Word | Marks | Overwriting | Fading |
|---|---|---|---|
| primacy | 0.53 | -0.01 | -0.23 |
| recency | -0.32 | 0.01 | 0.31 |
| earlier | 0.66 | -0.02 | -0.31 |
| earliest | 0.39 | -0.01 | -0.19 |
| first | 0.84 | -0.02 | -0.27 |
| former | 0.25 | 0.02 | -0.14 |
| last | -0.44 | 0.02 | 0.44 |
| later | -0.26 | 0.02 | 0.32 |
| latter | -0.02 | -0.01 | 0.18 |
| most recent | -0.55 | 0.02 | 0.32 |

| Three inputs | Accuracy |
|---|---|
| first | R1E1F1 | 0.56 [0.52, 0.59] |
| first | R0E1F1 | 0.39 [0.36, 0.41] |
| first | R0E0F0 | 0.39 [0.36, 0.42] |
| second | R1E1F1 | 0.45 [0.43, 0.48] |
| second | R0E1F1 | 0.46 [0.43, 0.48] |
| second | R0E0F0 | 0.49 [0.47, 0.51] |
| third | R1E1F1 | 0.54 [0.50, 0.57] |
| third | R0E1F1 | 0.63 [0.61, 0.66] |
| third | R0E0F0 | 0.57 [0.55, 0.59] |
| last | R1E1F1 | 0.57 [0.54, 0.60] |
| last | R0E1F1 | 0.65 [0.62, 0.68] |
| last | R0E0F0 | 0.57 [0.54, 0.59] |

| Which input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 0.56 [0.54, 0.59] | 0.51 [0.49, 0.52] | 0.48 [0.45, 0.51] |
| together + labels | 0.66 [0.63, 0.69] | 0.70 [0.67, 0.72] | 0.65 [0.62, 0.68] |
| apart | 0.47 [0.45, 0.49] | 0.50 [0.48, 0.53] | 0.50 [0.47, 0.53] |
| apart + labels | 0.52 [0.50, 0.53] | 0.52 [0.50, 0.55] | 0.53 [0.50, 0.55] |
| apart + one mark | 0.52 [0.50, 0.55] | 0.50 [0.47, 0.52] | 0.49 [0.47, 0.51] |
| apart + one mark + labels | 0.66 [0.63, 0.69] | 0.64 [0.62, 0.66] | 0.60 [0.58, 0.63] |
| apart + counted marks | 0.52 [0.50, 0.55] | 0.50 [0.48, 0.52] | 0.48 [0.45, 0.51] |
| apart + counted marks + labels | 0.66 [0.63, 0.69] | 0.65 [0.62, 0.67] | 0.60 [0.57, 0.63] |
| apart, last state only | 0.47 [0.45, 0.48] | 0.52 [0.50, 0.53] | 0.53 [0.50, 0.55] |
| apart, last state only + labels | 0.51 [0.49, 0.52] | 0.54 [0.51, 0.56] | 0.56 [0.53, 0.58] |
| apart, last state only + one mark | 0.52 [0.49, 0.54] | 0.52 [0.50, 0.54] | 0.51 [0.50, 0.53] |
| apart, last state only + one mark + labels | 0.65 [0.61, 0.68] | 0.63 [0.61, 0.65] | 0.60 [0.57, 0.62] |

| Any input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 0.88 [0.83, 0.92] | 0.86 [0.81, 0.90] | 0.85 [0.81, 0.90] |
| together + labels | 0.86 [0.81, 0.90] | 0.83 [0.79, 0.88] | 0.84 [0.80, 0.89] |
| apart | 0.83 [0.79, 0.88] | 0.77 [0.71, 0.81] | 0.70 [0.66, 0.76] |
| apart + labels | 0.87 [0.82, 0.92] | 0.81 [0.77, 0.85] | 0.80 [0.74, 0.84] |
| apart + one mark | 0.82 [0.78, 0.87] | 0.77 [0.72, 0.81] | 0.66 [0.61, 0.70] |
| apart + one mark + labels | 0.81 [0.76, 0.85] | 0.74 [0.69, 0.79] | 0.69 [0.64, 0.73] |
| apart + counted marks | 0.82 [0.78, 0.87] | 0.78 [0.73, 0.82] | 0.79 [0.74, 0.83] |
| apart + counted marks + labels | 0.81 [0.76, 0.85] | 0.75 [0.70, 0.80] | 0.77 [0.71, 0.81] |
| apart, last state only | 0.81 [0.76, 0.85] | 0.75 [0.70, 0.80] | 0.72 [0.68, 0.78] |
| apart, last state only + labels | 0.85 [0.81, 0.90] | 0.80 [0.75, 0.84] | 0.78 [0.73, 0.83] |
| apart, last state only + one mark | 0.76 [0.71, 0.81] | 0.68 [0.63, 0.72] | 0.67 [0.62, 0.71] |
| apart, last state only + one mark + labels | 0.74 [0.69, 0.79] | 0.69 [0.65, 0.73] | 0.68 [0.63, 0.72] |

## Qwen3.5-2B, docci

| Claim | Holds? | Evidence |
|---|---|---|
| The model follows order words at all | yes | right on 82% [80%, 83%] of order questions (chance 50%); if this row fails, the rows below say little |
| Necessary | yes | switching off all three routes leaves -0% of the order signal [-0%, -0%]; order-free accuracy changes by +7% |
| Free of content | yes | starting input 2 from the state of an unrelated input keeps 100% [99%, 101%] of the order signal |
| Sufficient | yes | giving the model the state of the reversed order turns the signal to -90% [-91%, -89%] (-100% = full reversal) |
| Not positions | yes | swapping rotary positions instead leaves 99% [99%, 100%] |
| The carried state alone gives no order | yes | without marks and overwriting, fading alone leaves -0.03 nats [-0.04, -0.02] of 2.24 |
| Strength erodes order | yes | each doubling of the older memory's strength changes the order signal by -0.08 nats [-0.09, -0.07] |
| Inputs encoded apart lose their order, not their content | yes | two inputs: order accuracy -36% [-40%, -33%], content accuracy +1% [-6%, +8%] |
| One borrowed mark brings it back | yes | two inputs: order accuracy +30% [+26%, +34%] over encoding apart, with nothing recomputed |
| Longer lists need counted marks | yes | 4 and 8 inputs: counted marks against one mark +9% [+7%, +11%] |

| Condition | Order margin | Order accuracy | Order-free accuracy | Share of intact |
|---|---|---|---|---|
| R1E1F1 | 2.02 [1.94, 2.10] | 0.82 [0.80, 0.83] | 0.73 [0.71, 0.75] | 1.00 [1.00, 1.00] |
| R1E1F0 | 1.91 [1.83, 1.99] | 0.80 [0.78, 0.82] | 0.67 [0.65, 0.69] | 0.95 [0.94, 0.96] |
| R1E0F1 | 2.01 [1.92, 2.09] | 0.80 [0.78, 0.82] | 0.82 [0.80, 0.84] | 1.00 [0.98, 1.01] |
| R1E0F0 | 1.91 [1.83, 1.99] | 0.79 [0.77, 0.80] | 0.75 [0.73, 0.78] | 0.95 [0.93, 0.97] |
| R0E1F1 | -0.02 [-0.02, -0.01] | 0.49 [0.48, 0.49] | 0.71 [0.69, 0.74] | -0.01 [-0.01, -0.01] |
| R0E1F0 | -0.01 [-0.01, -0.01] | 0.49 [0.48, 0.49] | 0.73 [0.71, 0.75] | -0.01 [-0.01, -0.00] |
| R0E0F1 | -0.01 [-0.02, -0.01] | 0.49 [0.49, 0.50] | 0.77 [0.75, 0.79] | -0.01 [-0.01, -0.01] |
| R0E0F0 | -0.01 [-0.01, -0.00] | 0.49 [0.49, 0.50] | 0.79 [0.77, 0.82] | -0.00 [-0.00, -0.00] |
| unrelated input | 2.01 [1.93, 2.09] | 0.82 [0.80, 0.84] | 0.71 [0.70, 0.73] | 1.00 [0.99, 1.01] |
| position swap | 2.00 [1.92, 2.08] | 0.81 [0.79, 0.83] | 0.73 [0.71, 0.75] | 0.99 [0.99, 1.00] |
| attention cut | 1.64 [1.57, 1.71] | 0.79 [0.77, 0.81] | 0.72 [0.70, 0.74] | 0.81 [0.80, 0.83] |
| attention cut + routes off | 0.00 [-0.00, 0.00] | 0.49 [0.49, 0.49] | 0.79 [0.76, 0.81] | 0.00 [-0.00, 0.00] |
| transplant marks | -1.37 [-1.43, -1.32] | 0.30 [0.28, 0.31] | 0.66 [0.64, 0.67] | -0.68 [-0.69, -0.67] |
| transplant carried state | 1.89 [1.81, 1.96] | 0.79 [0.77, 0.80] | 0.69 [0.67, 0.71] | 0.94 [0.93, 0.94] |
| transplant both | -1.82 [-1.89, -1.74] | 0.19 [0.17, 0.20] | 0.73 [0.71, 0.76] | -0.90 [-0.91, -0.89] |

| Word | Marks | Overwriting | Fading |
|---|---|---|---|
| primacy | 2.55 | 0.22 | -0.07 |
| recency | 1.40 | -0.22 | 0.17 |
| earlier | 2.58 | 0.22 | -0.07 |
| earliest | 2.20 | 0.22 | -0.11 |
| first | 3.06 | 0.23 | -0.03 |
| former | 2.38 | 0.19 | -0.08 |
| last | 1.32 | -0.31 | 0.22 |
| later | 1.57 | -0.17 | 0.17 |
| latter | 1.37 | -0.18 | 0.12 |
| most recent | 1.32 | -0.20 | 0.16 |

| Three inputs | Accuracy |
|---|---|
| first | R1E1F1 | 0.89 [0.86, 0.92] |
| first | R0E1F1 | 0.37 [0.34, 0.40] |
| first | R0E0F0 | 0.39 [0.37, 0.42] |
| second | R1E1F1 | 0.80 [0.77, 0.84] |
| second | R0E1F1 | 0.46 [0.44, 0.49] |
| second | R0E0F0 | 0.50 [0.48, 0.52] |
| third | R1E1F1 | 0.82 [0.79, 0.86] |
| third | R0E1F1 | 0.63 [0.61, 0.67] |
| third | R0E0F0 | 0.57 [0.55, 0.59] |
| last | R1E1F1 | 0.81 [0.78, 0.84] |
| last | R0E1F1 | 0.63 [0.60, 0.66] |
| last | R0E0F0 | 0.58 [0.56, 0.60] |

| Which input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 0.85 [0.82, 0.88] | 0.81 [0.78, 0.83] | 0.71 [0.69, 0.73] |
| together + labels | 0.73 [0.69, 0.77] | 0.80 [0.78, 0.82] | 0.79 [0.76, 0.81] |
| apart | 0.48 [0.47, 0.50] | 0.50 [0.48, 0.52] | 0.51 [0.49, 0.53] |
| apart + labels | 0.52 [0.50, 0.54] | 0.50 [0.48, 0.52] | 0.52 [0.49, 0.54] |
| apart + one mark | 0.79 [0.75, 0.82] | 0.63 [0.61, 0.65] | 0.61 [0.58, 0.63] |
| apart + one mark + labels | 0.70 [0.67, 0.73] | 0.62 [0.60, 0.64] | 0.59 [0.56, 0.61] |
| apart + counted marks | 0.79 [0.75, 0.82] | 0.74 [0.71, 0.76] | 0.68 [0.65, 0.70] |
| apart + counted marks + labels | 0.70 [0.67, 0.73] | 0.71 [0.68, 0.73] | 0.67 [0.65, 0.70] |
| apart, last state only | 0.49 [0.47, 0.51] | 0.51 [0.49, 0.53] | 0.54 [0.52, 0.56] |
| apart, last state only + labels | 0.51 [0.49, 0.52] | 0.50 [0.48, 0.51] | 0.51 [0.50, 0.52] |
| apart, last state only + one mark | 0.76 [0.72, 0.79] | 0.63 [0.61, 0.65] | 0.61 [0.58, 0.63] |
| apart, last state only + one mark + labels | 0.68 [0.65, 0.71] | 0.58 [0.56, 0.60] | 0.57 [0.55, 0.59] |

| Any input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 0.75 [0.70, 0.80] | 0.85 [0.81, 0.90] | 0.89 [0.84, 0.93] |
| together + labels | 0.61 [0.57, 0.66] | 0.68 [0.63, 0.72] | 0.76 [0.70, 0.81] |
| apart | 0.76 [0.70, 0.81] | 0.69 [0.64, 0.73] | 0.60 [0.56, 0.65] |
| apart + labels | 0.63 [0.58, 0.68] | 0.60 [0.56, 0.64] | 0.58 [0.55, 0.62] |
| apart + one mark | 0.72 [0.67, 0.77] | 0.82 [0.77, 0.86] | 0.80 [0.74, 0.85] |
| apart + one mark + labels | 0.57 [0.54, 0.60] | 0.55 [0.53, 0.58] | 0.53 [0.51, 0.56] |
| apart + counted marks | 0.72 [0.67, 0.77] | 0.80 [0.75, 0.84] | 0.83 [0.78, 0.88] |
| apart + counted marks + labels | 0.57 [0.54, 0.60] | 0.61 [0.57, 0.66] | 0.62 [0.58, 0.67] |
| apart, last state only | 0.71 [0.66, 0.77] | 0.66 [0.61, 0.70] | 0.64 [0.59, 0.69] |
| apart, last state only + labels | 0.60 [0.56, 0.64] | 0.52 [0.51, 0.54] | 0.54 [0.51, 0.56] |
| apart, last state only + one mark | 0.65 [0.60, 0.69] | 0.81 [0.77, 0.86] | 0.79 [0.73, 0.83] |
| apart, last state only + one mark + labels | 0.56 [0.53, 0.58] | 0.52 [0.51, 0.54] | 0.52 [0.50, 0.54] |

## Qwen3.5-2B, squad

| Claim | Holds? | Evidence |
|---|---|---|
| The model follows order words at all | **NO** | right on 57% [56%, 58%] of order questions (chance 50%); if this row fails, the rows below say little |
| Necessary | yes | switching off all three routes leaves 4% of the order signal [3%, 6%]; order-free accuracy changes by -4% |
| Free of content | yes | starting input 2 from the state of an unrelated input keeps 99% [96%, 102%] of the order signal |
| Sufficient | yes | giving the model the state of the reversed order turns the signal to -82% [-84%, -80%] (-100% = full reversal) |
| Not positions | yes | swapping rotary positions instead leaves 95% [94%, 97%] |
| The carried state alone gives no order | yes | without marks and overwriting, fading alone leaves 0.03 nats [0.02, 0.04] of 0.31 |
| Strength erodes order | yes | each doubling of the older memory's strength changes the order signal by -0.03 nats [-0.03, -0.02] |
| Inputs encoded apart lose their order, not their content | **NO** | two inputs: order accuracy -10% [-14%, -6%], content accuracy -4% [-8%, +0%] |
| One borrowed mark brings it back | yes | two inputs: order accuracy +7% [+4%, +10%] over encoding apart, with nothing recomputed |
| Longer lists need counted marks | **NO** | 4 and 8 inputs: counted marks against one mark +0% [-2%, +2%] |

| Condition | Order margin | Order accuracy | Order-free accuracy | Share of intact |
|---|---|---|---|---|
| R1E1F1 | 0.22 [0.21, 0.24] | 0.57 [0.56, 0.58] | 0.76 [0.74, 0.79] | 1.00 [1.00, 1.00] |
| R1E1F0 | 0.18 [0.17, 0.20] | 0.55 [0.54, 0.56] | 0.76 [0.74, 0.79] | 0.81 [0.78, 0.84] |
| R1E0F1 | 0.22 [0.20, 0.23] | 0.56 [0.55, 0.57] | 0.76 [0.73, 0.78] | 0.97 [0.95, 1.00] |
| R1E0F0 | 0.14 [0.13, 0.15] | 0.53 [0.53, 0.54] | 0.69 [0.67, 0.71] | 0.61 [0.58, 0.64] |
| R0E1F1 | 0.02 [0.01, 0.02] | 0.48 [0.48, 0.49] | 0.75 [0.73, 0.77] | 0.08 [0.06, 0.10] |
| R0E1F0 | 0.01 [0.00, 0.01] | 0.48 [0.48, 0.49] | 0.75 [0.72, 0.77] | 0.03 [0.01, 0.05] |
| R0E0F1 | 0.01 [0.01, 0.02] | 0.49 [0.48, 0.49] | 0.73 [0.71, 0.75] | 0.06 [0.04, 0.08] |
| R0E0F0 | 0.01 [0.01, 0.01] | 0.48 [0.48, 0.49] | 0.73 [0.70, 0.75] | 0.04 [0.03, 0.06] |
| unrelated input | 0.22 [0.21, 0.24] | 0.56 [0.55, 0.57] | 0.74 [0.72, 0.77] | 0.99 [0.96, 1.02] |
| position swap | 0.21 [0.20, 0.23] | 0.56 [0.55, 0.57] | 0.76 [0.74, 0.79] | 0.95 [0.94, 0.97] |
| attention cut | 0.18 [0.17, 0.19] | 0.55 [0.54, 0.56] | 0.76 [0.73, 0.78] | 0.80 [0.78, 0.82] |
| attention cut + routes off | 0.00 [0.00, 0.01] | 0.48 [0.48, 0.49] | 0.72 [0.69, 0.74] | 0.02 [0.00, 0.03] |
| transplant marks | -0.10 [-0.12, -0.09] | 0.44 [0.43, 0.45] | 0.73 [0.71, 0.75] | -0.46 [-0.50, -0.43] |
| transplant carried state | 0.13 [0.11, 0.14] | 0.53 [0.53, 0.54] | 0.73 [0.71, 0.75] | 0.56 [0.52, 0.60] |
| transplant both | -0.18 [-0.20, -0.17] | 0.41 [0.40, 0.42] | 0.77 [0.75, 0.80] | -0.82 [-0.84, -0.80] |

| Word | Marks | Overwriting | Fading |
|---|---|---|---|
| primacy | 0.42 | -0.09 | -0.18 |
| recency | -0.07 | 0.11 | 0.24 |
| earlier | 0.43 | -0.11 | -0.23 |
| earliest | 0.37 | -0.08 | -0.17 |
| first | 0.51 | -0.10 | -0.19 |
| former | 0.37 | -0.06 | -0.11 |
| last | -0.05 | 0.12 | 0.28 |
| later | -0.08 | 0.12 | 0.26 |
| latter | 0.08 | 0.05 | 0.17 |
| most recent | -0.24 | 0.13 | 0.25 |

| Three inputs | Accuracy |
|---|---|
| first | R1E1F1 | 0.53 [0.50, 0.56] |
| first | R0E1F1 | 0.38 [0.35, 0.41] |
| first | R0E0F0 | 0.43 [0.41, 0.45] |
| second | R1E1F1 | 0.47 [0.44, 0.50] |
| second | R0E1F1 | 0.45 [0.42, 0.47] |
| second | R0E0F0 | 0.49 [0.47, 0.50] |
| third | R1E1F1 | 0.61 [0.58, 0.65] |
| third | R0E1F1 | 0.61 [0.58, 0.64] |
| third | R0E0F0 | 0.54 [0.52, 0.56] |
| last | R1E1F1 | 0.68 [0.65, 0.72] |
| last | R0E1F1 | 0.66 [0.63, 0.70] |
| last | R0E0F0 | 0.54 [0.52, 0.56] |

| Which input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 0.57 [0.55, 0.60] | 0.52 [0.50, 0.54] | 0.50 [0.47, 0.52] |
| together + labels | 0.73 [0.70, 0.77] | 0.70 [0.67, 0.72] | 0.60 [0.57, 0.63] |
| apart | 0.47 [0.45, 0.49] | 0.50 [0.48, 0.52] | 0.50 [0.48, 0.52] |
| apart + labels | 0.49 [0.47, 0.51] | 0.51 [0.49, 0.52] | 0.50 [0.48, 0.52] |
| apart + one mark | 0.54 [0.52, 0.56] | 0.51 [0.49, 0.53] | 0.48 [0.46, 0.51] |
| apart + one mark + labels | 0.70 [0.67, 0.73] | 0.61 [0.59, 0.63] | 0.58 [0.56, 0.61] |
| apart + counted marks | 0.54 [0.52, 0.56] | 0.51 [0.49, 0.53] | 0.48 [0.46, 0.51] |
| apart + counted marks + labels | 0.70 [0.67, 0.73] | 0.63 [0.60, 0.65] | 0.61 [0.58, 0.64] |
| apart, last state only | 0.47 [0.44, 0.49] | 0.52 [0.50, 0.54] | 0.52 [0.50, 0.54] |
| apart, last state only + labels | 0.50 [0.48, 0.52] | 0.52 [0.50, 0.54] | 0.53 [0.51, 0.54] |
| apart, last state only + one mark | 0.51 [0.48, 0.54] | 0.53 [0.50, 0.55] | 0.49 [0.46, 0.51] |
| apart, last state only + one mark + labels | 0.69 [0.66, 0.73] | 0.61 [0.59, 0.63] | 0.57 [0.55, 0.59] |

| Any input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 0.80 [0.75, 0.84] | 0.85 [0.81, 0.90] | 0.84 [0.79, 0.89] |
| together + labels | 0.90 [0.85, 0.94] | 0.91 [0.86, 0.94] | 0.92 [0.89, 0.95] |
| apart | 0.76 [0.71, 0.81] | 0.67 [0.62, 0.71] | 0.62 [0.58, 0.67] |
| apart + labels | 0.83 [0.79, 0.88] | 0.69 [0.65, 0.74] | 0.62 [0.58, 0.67] |
| apart + one mark | 0.81 [0.76, 0.85] | 0.77 [0.72, 0.82] | 0.66 [0.61, 0.70] |
| apart + one mark + labels | 0.90 [0.85, 0.94] | 0.82 [0.78, 0.86] | 0.69 [0.65, 0.74] |
| apart + counted marks | 0.81 [0.76, 0.85] | 0.79 [0.74, 0.83] | 0.81 [0.77, 0.85] |
| apart + counted marks + labels | 0.90 [0.85, 0.94] | 0.85 [0.81, 0.90] | 0.86 [0.81, 0.91] |
| apart, last state only | 0.73 [0.69, 0.78] | 0.67 [0.62, 0.71] | 0.61 [0.57, 0.65] |
| apart, last state only + labels | 0.83 [0.78, 0.88] | 0.73 [0.69, 0.79] | 0.66 [0.61, 0.70] |
| apart, last state only + one mark | 0.81 [0.76, 0.85] | 0.76 [0.71, 0.81] | 0.67 [0.62, 0.71] |
| apart, last state only + one mark + labels | 0.88 [0.83, 0.92] | 0.80 [0.75, 0.85] | 0.69 [0.64, 0.73] |

## Qwen3.5-4B, docci

| Claim | Holds? | Evidence |
|---|---|---|
| The model follows order words at all | yes | right on 95% [94%, 97%] of order questions (chance 50%); if this row fails, the rows below say little |
| Necessary | **NO** | switching off all three routes leaves 0% of the order signal [0%, 0%]; order-free accuracy changes by -19% |
| Free of content | yes | starting input 2 from the state of an unrelated input keeps 100% [100%, 101%] of the order signal |
| Sufficient | yes | giving the model the state of the reversed order turns the signal to -89% [-89%, -88%] (-100% = full reversal) |
| Not positions | yes | swapping rotary positions instead leaves 101% [101%, 102%] |
| The carried state alone gives no order | yes | without marks and overwriting, fading alone leaves 0.05 nats [0.04, 0.06] of 8.02 |
| Strength erodes order | yes | each doubling of the older memory's strength changes the order signal by -1.06 nats [-1.10, -1.03] |
| Inputs encoded apart lose their order, not their content | **NO** | two inputs: order accuracy -47% [-50%, -44%], content accuracy -24% [-28%, -18%] |
| One borrowed mark brings it back | yes | two inputs: order accuracy +47% [+44%, +50%] over encoding apart, with nothing recomputed |
| Longer lists need counted marks | yes | 4 and 8 inputs: counted marks against one mark +9% [+7%, +10%] |

| Condition | Order margin | Order accuracy | Order-free accuracy | Share of intact |
|---|---|---|---|---|
| R1E1F1 | 7.34 [7.16, 7.52] | 0.95 [0.94, 0.97] | 0.91 [0.90, 0.93] | 1.00 [1.00, 1.00] |
| R1E1F0 | 7.18 [7.00, 7.36] | 0.95 [0.93, 0.96] | 0.90 [0.88, 0.92] | 0.98 [0.97, 0.98] |
| R1E0F1 | 7.95 [7.76, 8.14] | 0.89 [0.87, 0.90] | 0.77 [0.74, 0.79] | 1.08 [1.07, 1.09] |
| R1E0F0 | 7.18 [6.99, 7.38] | 0.88 [0.87, 0.90] | 0.75 [0.72, 0.77] | 0.98 [0.96, 0.99] |
| R0E1F1 | 0.03 [0.02, 0.04] | 0.48 [0.47, 0.48] | 0.68 [0.66, 0.70] | 0.00 [0.00, 0.01] |
| R0E1F0 | 0.02 [0.01, 0.02] | 0.48 [0.48, 0.49] | 0.68 [0.66, 0.70] | 0.00 [0.00, 0.00] |
| R0E0F1 | 0.03 [0.02, 0.03] | 0.48 [0.48, 0.49] | 0.73 [0.71, 0.75] | 0.00 [0.00, 0.00] |
| R0E0F0 | 0.01 [0.01, 0.02] | 0.48 [0.48, 0.49] | 0.73 [0.71, 0.75] | 0.00 [0.00, 0.00] |
| unrelated input | 7.35 [7.17, 7.53] | 0.96 [0.95, 0.97] | 0.91 [0.89, 0.93] | 1.00 [1.00, 1.01] |
| position swap | 7.45 [7.27, 7.63] | 0.95 [0.94, 0.96] | 0.91 [0.89, 0.92] | 1.01 [1.01, 1.02] |
| attention cut | 5.63 [5.45, 5.81] | 0.92 [0.91, 0.94] | 0.92 [0.90, 0.94] | 0.77 [0.75, 0.78] |
| attention cut + routes off | 0.00 [-0.00, 0.00] | 0.48 [0.48, 0.49] | 0.72 [0.69, 0.74] | 0.00 [-0.00, 0.00] |
| transplant marks | -3.95 [-4.08, -3.83] | 0.23 [0.22, 0.25] | 0.80 [0.78, 0.82] | -0.54 [-0.55, -0.53] |
| transplant carried state | 6.82 [6.64, 7.00] | 0.95 [0.94, 0.96] | 0.90 [0.88, 0.91] | 0.93 [0.92, 0.94] |
| transplant both | -6.51 [-6.69, -6.33] | 0.06 [0.04, 0.07] | 0.91 [0.89, 0.92] | -0.89 [-0.89, -0.88] |

| Word | Marks | Overwriting | Fading |
|---|---|---|---|
| primacy | 8.18 | -0.24 | -0.02 |
| recency | 6.50 | -0.16 | 0.40 |
| earlier | 8.35 | -0.22 | 0.08 |
| earliest | 8.67 | -0.40 | 0.02 |
| first | 9.05 | -0.22 | -0.08 |
| former | 6.64 | -0.15 | -0.10 |
| last | 7.06 | -0.22 | 0.41 |
| later | 6.78 | -0.16 | 0.31 |
| latter | 6.25 | -0.34 | 0.27 |
| most recent | 5.92 | 0.08 | 0.60 |

| Three inputs | Accuracy |
|---|---|
| first | R1E1F1 | 0.98 [0.97, 0.99] |
| first | R0E1F1 | 0.37 [0.34, 0.39] |
| first | R0E0F0 | 0.36 [0.33, 0.39] |
| second | R1E1F1 | 0.97 [0.95, 0.98] |
| second | R0E1F1 | 0.44 [0.42, 0.46] |
| second | R0E0F0 | 0.50 [0.48, 0.53] |
| third | R1E1F1 | 0.97 [0.95, 0.98] |
| third | R0E1F1 | 0.61 [0.58, 0.64] |
| third | R0E0F0 | 0.58 [0.56, 0.61] |
| last | R1E1F1 | 0.97 [0.95, 0.98] |
| last | R0E1F1 | 0.65 [0.62, 0.69] |
| last | R0E0F0 | 0.60 [0.57, 0.63] |

| Which input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 0.96 [0.94, 0.98] | 0.96 [0.95, 0.98] | 0.85 [0.84, 0.87] |
| together + labels | 0.89 [0.86, 0.92] | 0.92 [0.90, 0.94] | 0.94 [0.92, 0.95] |
| apart | 0.49 [0.47, 0.51] | 0.50 [0.49, 0.51] | 0.50 [0.49, 0.51] |
| apart + labels | 0.56 [0.54, 0.59] | 0.52 [0.50, 0.54] | 0.51 [0.50, 0.53] |
| apart + one mark | 0.96 [0.94, 0.98] | 0.65 [0.63, 0.67] | 0.66 [0.63, 0.69] |
| apart + one mark + labels | 0.89 [0.86, 0.92] | 0.80 [0.78, 0.82] | 0.75 [0.72, 0.78] |
| apart + counted marks | 0.96 [0.94, 0.98] | 0.76 [0.74, 0.78] | 0.72 [0.70, 0.74] |
| apart + counted marks + labels | 0.89 [0.86, 0.92] | 0.85 [0.83, 0.87] | 0.81 [0.79, 0.83] |

| Any input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 0.95 [0.92, 0.98] | 0.98 [0.96, 0.99] | 0.94 [0.90, 0.97] |
| together + labels | 0.90 [0.85, 0.94] | 0.92 [0.88, 0.95] | 0.92 [0.88, 0.95] |
| apart | 0.71 [0.67, 0.77] | 0.62 [0.58, 0.67] | 0.55 [0.52, 0.57] |
| apart + labels | 0.81 [0.76, 0.85] | 0.70 [0.66, 0.76] | 0.56 [0.53, 0.59] |
| apart + one mark | 0.96 [0.94, 0.98] | 0.94 [0.90, 0.96] | 0.74 [0.69, 0.79] |
| apart + one mark + labels | 0.89 [0.84, 0.93] | 0.90 [0.85, 0.94] | 0.76 [0.70, 0.81] |
| apart + counted marks | 0.96 [0.94, 0.98] | 0.97 [0.95, 0.99] | 0.94 [0.90, 0.96] |
| apart + counted marks + labels | 0.89 [0.84, 0.93] | 0.92 [0.88, 0.95] | 0.82 [0.78, 0.87] |

## Qwen3.5-4B, mention

| Claim | Holds? | Evidence |
|---|---|---|
| The model follows order words at all | yes | right on 74% [73%, 75%] of order questions (chance 50%); if this row fails, the rows below say little |
| Inputs encoded apart lose their order, not their content | yes | two inputs: order accuracy -20% [-24%, -16%], content accuracy -2% [-4%, +0%] |
| One borrowed mark brings it back | yes | two inputs: order accuracy +10% [+7%, +13%] over encoding apart, with nothing recomputed |
| Longer lists need counted marks | **NO** | 4 and 8 inputs: counted marks against one mark +0% [-1%, +2%] |

| Condition | Order margin | Order accuracy | Order-free accuracy | Share of intact |
|---|---|---|---|---|
| R1E1F1 | 1.62 [1.55, 1.68] | 0.74 [0.73, 0.75] | 0.99 [0.98, 0.99] | 1.00 [1.00, 1.00] |
| R0E1F1 | 0.03 [0.01, 0.05] | 0.51 [0.50, 0.51] | 0.99 [0.99, 1.00] | 0.02 [0.01, 0.03] |
| unrelated input | 1.70 [1.64, 1.77] | 0.75 [0.74, 0.76] | 0.99 [0.98, 0.99] | 1.05 [1.03, 1.08] |
| attention cut | 1.10 [1.05, 1.16] | 0.68 [0.67, 0.69] | 0.99 [0.98, 0.99] | 0.68 [0.67, 0.70] |

| Which input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 0.72 [0.68, 0.75] | 0.57 [0.56, 0.59] | 0.53 [0.51, 0.54] |
| together + labels | 1.00 [0.99, 1.00] | 0.99 [0.98, 0.99] | 0.95 [0.94, 0.97] |
| apart | 0.52 [0.49, 0.54] | 0.51 [0.49, 0.53] | 0.52 [0.49, 0.55] |
| apart + labels | 0.53 [0.51, 0.55] | 0.51 [0.49, 0.53] | 0.54 [0.52, 0.56] |
| apart + one mark | 0.62 [0.59, 0.65] | 0.55 [0.53, 0.57] | 0.52 [0.49, 0.54] |
| apart + one mark + labels | 1.00 [0.99, 1.00] | 0.74 [0.71, 0.76] | 0.74 [0.71, 0.76] |
| apart + counted marks | 0.62 [0.59, 0.65] | 0.55 [0.53, 0.56] | 0.52 [0.50, 0.54] |
| apart + counted marks + labels | 1.00 [0.99, 1.00] | 0.85 [0.83, 0.88] | 0.66 [0.63, 0.68] |

| Any input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 0.99 [0.98, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| together + labels | 0.99 [0.97, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| apart | 0.98 [0.96, 0.99] | 0.99 [0.97, 1.00] | 0.94 [0.91, 0.97] |
| apart + labels | 0.99 [0.98, 1.00] | 1.00 [1.00, 1.00] | 0.96 [0.93, 0.98] |
| apart + one mark | 0.99 [0.98, 1.00] | 1.00 [1.00, 1.00] | 0.98 [0.96, 1.00] |
| apart + one mark + labels | 0.98 [0.96, 1.00] | 1.00 [1.00, 1.00] | 0.98 [0.96, 0.99] |
| apart + counted marks | 0.99 [0.98, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| apart + counted marks + labels | 0.98 [0.96, 1.00] | 0.99 [0.98, 1.00] | 1.00 [1.00, 1.00] |

## Qwen3.5-4B, squad

| Claim | Holds? | Evidence |
|---|---|---|
| The model follows order words at all | yes | right on 61% [60%, 62%] of order questions (chance 50%); if this row fails, the rows below say little |
| Necessary | yes | switching off all three routes leaves 1% of the order signal [-0%, 2%]; order-free accuracy changes by +2% |
| Free of content | yes | starting input 2 from the state of an unrelated input keeps 104% [101%, 107%] of the order signal |
| Sufficient | yes | giving the model the state of the reversed order turns the signal to -79% [-81%, -77%] (-100% = full reversal) |
| Not positions | yes | swapping rotary positions instead leaves 94% [92%, 96%] |
| The carried state alone gives no order | yes | without marks and overwriting, fading alone leaves 0.02 nats [0.01, 0.04] of 0.63 |
| Strength erodes order | yes | each doubling of the older memory's strength changes the order signal by -0.03 nats [-0.04, -0.02] |
| Inputs encoded apart lose their order, not their content | yes | two inputs: order accuracy -16% [-19%, -12%], content accuracy +2% [-2%, +4%] |
| One borrowed mark brings it back | yes | two inputs: order accuracy +11% [+8%, +14%] over encoding apart, with nothing recomputed |
| Longer lists need counted marks | **NO** | 4 and 8 inputs: counted marks against one mark +0% [-1%, +2%] |

| Condition | Order margin | Order accuracy | Order-free accuracy | Share of intact |
|---|---|---|---|---|
| R1E1F1 | 0.66 [0.62, 0.70] | 0.61 [0.60, 0.62] | 0.81 [0.79, 0.83] | 1.00 [1.00, 1.00] |
| R1E1F0 | 0.49 [0.46, 0.53] | 0.58 [0.57, 0.59] | 0.79 [0.76, 0.81] | 0.75 [0.73, 0.77] |
| R1E0F1 | 0.56 [0.53, 0.60] | 0.60 [0.59, 0.61] | 0.80 [0.78, 0.82] | 0.86 [0.84, 0.88] |
| R1E0F0 | 0.29 [0.27, 0.31] | 0.55 [0.54, 0.55] | 0.67 [0.65, 0.68] | 0.43 [0.41, 0.46] |
| R0E1F1 | 0.01 [0.00, 0.02] | 0.49 [0.49, 0.50] | 0.83 [0.81, 0.85] | 0.02 [0.00, 0.03] |
| R0E1F0 | 0.00 [-0.01, 0.01] | 0.49 [0.49, 0.50] | 0.83 [0.81, 0.85] | 0.00 [-0.01, 0.02] |
| R0E0F1 | 0.01 [0.00, 0.02] | 0.49 [0.49, 0.50] | 0.83 [0.81, 0.85] | 0.02 [0.00, 0.03] |
| R0E0F0 | 0.01 [-0.00, 0.01] | 0.49 [0.48, 0.49] | 0.83 [0.81, 0.86] | 0.01 [-0.00, 0.02] |
| unrelated input | 0.68 [0.64, 0.73] | 0.62 [0.61, 0.63] | 0.82 [0.80, 0.84] | 1.04 [1.01, 1.07] |
| position swap | 0.62 [0.59, 0.65] | 0.61 [0.60, 0.62] | 0.82 [0.80, 0.84] | 0.94 [0.92, 0.96] |
| attention cut | 0.45 [0.42, 0.48] | 0.58 [0.57, 0.59] | 0.80 [0.78, 0.82] | 0.68 [0.67, 0.70] |
| attention cut + routes off | 0.00 [-0.00, 0.01] | 0.49 [0.49, 0.50] | 0.82 [0.79, 0.84] | 0.00 [-0.01, 0.01] |
| transplant marks | -0.25 [-0.27, -0.23] | 0.44 [0.44, 0.45] | 0.78 [0.76, 0.80] | -0.38 [-0.40, -0.36] |
| transplant carried state | 0.36 [0.33, 0.39] | 0.56 [0.55, 0.57] | 0.81 [0.79, 0.83] | 0.54 [0.51, 0.58] |
| transplant both | -0.52 [-0.55, -0.49] | 0.39 [0.38, 0.40] | 0.83 [0.81, 0.85] | -0.79 [-0.81, -0.77] |

| Word | Marks | Overwriting | Fading |
|---|---|---|---|
| primacy | 1.07 | -0.09 | -0.25 |
| recency | -0.10 | 0.22 | 0.46 |
| earlier | 0.91 | -0.13 | -0.30 |
| earliest | 1.00 | -0.06 | -0.22 |
| first | 1.16 | -0.11 | -0.25 |
| former | 1.21 | -0.03 | -0.23 |
| last | -0.26 | 0.23 | 0.48 |
| later | -0.01 | 0.27 | 0.56 |
| latter | 0.32 | 0.21 | 0.42 |
| most recent | -0.46 | 0.16 | 0.37 |

| Three inputs | Accuracy |
|---|---|
| first | R1E1F1 | 0.59 [0.56, 0.62] |
| first | R0E1F1 | 0.44 [0.42, 0.46] |
| first | R0E0F0 | 0.46 [0.44, 0.48] |
| second | R1E1F1 | 0.56 [0.54, 0.59] |
| second | R0E1F1 | 0.44 [0.41, 0.47] |
| second | R0E0F0 | 0.50 [0.49, 0.52] |
| third | R1E1F1 | 0.61 [0.59, 0.64] |
| third | R0E1F1 | 0.59 [0.57, 0.62] |
| third | R0E0F0 | 0.50 [0.48, 0.52] |
| last | R1E1F1 | 0.62 [0.59, 0.65] |
| last | R0E1F1 | 0.59 [0.57, 0.62] |
| last | R0E0F0 | 0.52 [0.50, 0.54] |

| Which input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 0.64 [0.61, 0.67] | 0.54 [0.52, 0.56] | 0.50 [0.47, 0.52] |
| together + labels | 0.86 [0.83, 0.89] | 0.84 [0.81, 0.86] | 0.76 [0.73, 0.79] |
| apart | 0.49 [0.47, 0.51] | 0.48 [0.46, 0.50] | 0.49 [0.47, 0.52] |
| apart + labels | 0.54 [0.51, 0.57] | 0.49 [0.47, 0.52] | 0.51 [0.48, 0.54] |
| apart + one mark | 0.60 [0.57, 0.62] | 0.51 [0.48, 0.53] | 0.49 [0.46, 0.52] |
| apart + one mark + labels | 0.85 [0.82, 0.88] | 0.62 [0.60, 0.65] | 0.60 [0.58, 0.63] |
| apart + counted marks | 0.60 [0.57, 0.62] | 0.51 [0.49, 0.53] | 0.49 [0.46, 0.52] |
| apart + counted marks + labels | 0.85 [0.82, 0.88] | 0.68 [0.65, 0.71] | 0.57 [0.55, 0.60] |
| apart, last state only | 0.52 [0.49, 0.55] | 0.50 [0.48, 0.52] | 0.54 [0.51, 0.56] |
| apart, last state only + labels | 0.54 [0.51, 0.56] | 0.50 [0.48, 0.52] | 0.54 [0.51, 0.57] |
| apart, last state only + one mark | 0.61 [0.58, 0.64] | 0.52 [0.49, 0.54] | 0.52 [0.49, 0.54] |
| apart, last state only + one mark + labels | 0.84 [0.81, 0.87] | 0.62 [0.60, 0.64] | 0.63 [0.61, 0.65] |

| Any input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 0.88 [0.83, 0.92] | 0.87 [0.82, 0.91] | 0.87 [0.82, 0.91] |
| together + labels | 0.91 [0.87, 0.94] | 0.89 [0.85, 0.93] | 0.89 [0.84, 0.93] |
| apart | 0.89 [0.85, 0.93] | 0.79 [0.73, 0.83] | 0.74 [0.69, 0.80] |
| apart + labels | 0.89 [0.85, 0.93] | 0.82 [0.78, 0.86] | 0.75 [0.70, 0.80] |
| apart + one mark | 0.90 [0.85, 0.94] | 0.83 [0.79, 0.88] | 0.81 [0.77, 0.86] |
| apart + one mark + labels | 0.91 [0.86, 0.94] | 0.84 [0.80, 0.89] | 0.78 [0.73, 0.82] |
| apart + counted marks | 0.90 [0.85, 0.94] | 0.86 [0.81, 0.91] | 0.89 [0.84, 0.93] |
| apart + counted marks + labels | 0.91 [0.86, 0.94] | 0.86 [0.82, 0.91] | 0.91 [0.86, 0.94] |
| apart, last state only | 0.84 [0.80, 0.89] | 0.77 [0.71, 0.81] | 0.71 [0.67, 0.77] |
| apart, last state only + labels | 0.85 [0.81, 0.90] | 0.80 [0.75, 0.84] | 0.73 [0.69, 0.79] |
| apart, last state only + one mark | 0.86 [0.81, 0.90] | 0.81 [0.76, 0.85] | 0.72 [0.68, 0.78] |
| apart, last state only + one mark + labels | 0.89 [0.85, 0.93] | 0.83 [0.78, 0.88] | 0.71 [0.67, 0.77] |

## Qwen3.5-9B, docci

| Claim | Holds? | Evidence |
|---|---|---|
| The model follows order words at all | yes | right on 93% [92%, 94%] of order questions (chance 50%); if this row fails, the rows below say little |
| Necessary | **NO** | switching off all three routes leaves 1% of the order signal [1%, 1%]; order-free accuracy changes by -19% |
| Free of content | yes | starting input 2 from the state of an unrelated input keeps 100% [100%, 101%] of the order signal |
| Sufficient | yes | giving the model the state of the reversed order turns the signal to -62% [-64%, -61%] (-100% = full reversal) |
| Not positions | yes | swapping rotary positions instead leaves 99% [98%, 99%] |
| The carried state alone gives no order | yes | without marks and overwriting, fading alone leaves 0.02 nats [0.02, 0.03] of 4.06 |
| Strength erodes order | yes | each doubling of the older memory's strength changes the order signal by -0.19 nats [-0.21, -0.18] |
| Inputs encoded apart lose their order, not their content | **NO** | two inputs: order accuracy -47% [-50%, -44%], content accuracy -19% [-24%, -14%] |
| One borrowed mark brings it back | yes | two inputs: order accuracy +31% [+26%, +36%] over encoding apart, with nothing recomputed |
| Longer lists need counted marks | yes | 4 and 8 inputs: counted marks against one mark +10% [+8%, +12%] |

| Condition | Order margin | Order accuracy | Order-free accuracy | Share of intact |
|---|---|---|---|---|
| R1E1F1 | 3.52 [3.42, 3.62] | 0.93 [0.92, 0.94] | 0.96 [0.95, 0.97] | 1.00 [1.00, 1.00] |
| R1E1F0 | 2.50 [2.42, 2.58] | 0.89 [0.88, 0.91] | 0.94 [0.92, 0.95] | 0.71 [0.70, 0.72] |
| R1E0F1 | 2.75 [2.67, 2.84] | 0.92 [0.91, 0.93] | 0.97 [0.95, 0.98] | 0.78 [0.78, 0.79] |
| R1E0F0 | 1.81 [1.75, 1.87] | 0.86 [0.85, 0.88] | 0.96 [0.94, 0.97] | 0.52 [0.51, 0.52] |
| R0E1F1 | 0.03 [0.03, 0.04] | 0.49 [0.48, 0.49] | 0.77 [0.75, 0.79] | 0.01 [0.01, 0.01] |
| R0E1F0 | 0.03 [0.02, 0.03] | 0.49 [0.48, 0.49] | 0.77 [0.75, 0.79] | 0.01 [0.01, 0.01] |
| R0E0F1 | 0.03 [0.03, 0.04] | 0.49 [0.48, 0.49] | 0.77 [0.75, 0.79] | 0.01 [0.01, 0.01] |
| R0E0F0 | 0.02 [0.02, 0.03] | 0.49 [0.48, 0.49] | 0.78 [0.75, 0.80] | 0.01 [0.01, 0.01] |
| unrelated input | 3.53 [3.43, 3.64] | 0.93 [0.92, 0.94] | 0.96 [0.95, 0.97] | 1.00 [1.00, 1.01] |
| position swap | 3.47 [3.37, 3.58] | 0.93 [0.92, 0.93] | 0.96 [0.95, 0.97] | 0.99 [0.98, 0.99] |
| attention cut | 1.56 [1.49, 1.63] | 0.74 [0.72, 0.76] | 0.95 [0.94, 0.96] | 0.44 [0.43, 0.46] |
| attention cut + routes off | 0.00 [0.00, 0.01] | 0.49 [0.48, 0.49] | 0.77 [0.75, 0.80] | 0.00 [0.00, 0.00] |
| transplant marks | -0.75 [-0.79, -0.71] | 0.37 [0.36, 0.38] | 0.94 [0.92, 0.95] | -0.21 [-0.22, -0.20] |
| transplant carried state | 2.97 [2.87, 3.07] | 0.91 [0.90, 0.92] | 0.96 [0.94, 0.97] | 0.84 [0.84, 0.85] |
| transplant both | -2.19 [-2.28, -2.11] | 0.21 [0.19, 0.22] | 0.96 [0.94, 0.97] | -0.62 [-0.64, -0.61] |

| Word | Marks | Overwriting | Fading |
|---|---|---|---|
| primacy | 2.85 | 0.36 | 0.20 |
| recency | 2.40 | 0.38 | 0.80 |
| earlier | 2.34 | 0.28 | 0.39 |
| earliest | 2.84 | 0.36 | 0.20 |
| first | 3.69 | 0.56 | 0.16 |
| former | 2.53 | 0.26 | 0.05 |
| last | 2.40 | 0.38 | 0.89 |
| later | 2.63 | 0.37 | 0.75 |
| latter | 2.75 | 0.40 | 0.68 |
| most recent | 1.80 | 0.36 | 0.88 |

| Three inputs | Accuracy |
|---|---|
| first | R1E1F1 | 0.95 [0.93, 0.97] |
| first | R0E1F1 | 0.32 [0.29, 0.35] |
| first | R0E0F0 | 0.37 [0.33, 0.40] |
| second | R1E1F1 | 0.93 [0.91, 0.94] |
| second | R0E1F1 | 0.46 [0.44, 0.48] |
| second | R0E0F0 | 0.49 [0.47, 0.51] |
| third | R1E1F1 | 0.98 [0.96, 0.99] |
| third | R0E1F1 | 0.64 [0.61, 0.68] |
| third | R0E0F0 | 0.59 [0.57, 0.62] |
| last | R1E1F1 | 0.97 [0.96, 0.99] |
| last | R0E1F1 | 0.69 [0.66, 0.72] |
| last | R0E0F0 | 0.61 [0.58, 0.64] |

| Which input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 0.97 [0.96, 0.99] | 0.96 [0.95, 0.98] | 0.91 [0.90, 0.93] |
| together + labels | 0.97 [0.96, 0.99] | 0.98 [0.96, 0.99] | 0.97 [0.96, 0.98] |
| apart | 0.50 [0.47, 0.53] | 0.51 [0.49, 0.52] | 0.51 [0.50, 0.52] |
| apart + labels | 0.52 [0.50, 0.53] | 0.53 [0.51, 0.55] | 0.53 [0.51, 0.55] |
| apart + one mark | 0.81 [0.78, 0.85] | 0.59 [0.56, 0.61] | 0.58 [0.55, 0.61] |
| apart + one mark + labels | 0.96 [0.95, 0.98] | 0.78 [0.76, 0.80] | 0.71 [0.69, 0.74] |
| apart + counted marks | 0.81 [0.78, 0.85] | 0.73 [0.70, 0.76] | 0.65 [0.62, 0.67] |
| apart + counted marks + labels | 0.96 [0.95, 0.98] | 0.86 [0.84, 0.89] | 0.81 [0.79, 0.83] |

| Any input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 0.98 [0.96, 0.99] | 0.99 [0.97, 1.00] | 0.96 [0.94, 0.98] |
| together + labels | 0.97 [0.95, 0.99] | 0.98 [0.96, 0.99] | 0.94 [0.91, 0.97] |
| apart | 0.79 [0.74, 0.83] | 0.64 [0.59, 0.68] | 0.55 [0.53, 0.58] |
| apart + labels | 0.91 [0.87, 0.94] | 0.83 [0.79, 0.88] | 0.65 [0.60, 0.69] |
| apart + one mark | 0.96 [0.94, 0.98] | 0.97 [0.94, 0.99] | 0.92 [0.88, 0.95] |
| apart + one mark + labels | 0.97 [0.95, 0.99] | 0.97 [0.94, 0.99] | 0.92 [0.87, 0.95] |
| apart + counted marks | 0.96 [0.94, 0.98] | 0.98 [0.96, 0.99] | 0.95 [0.92, 0.97] |
| apart + counted marks + labels | 0.97 [0.95, 0.99] | 0.97 [0.95, 0.99] | 0.90 [0.85, 0.94] |

## Qwen3.5-9B, mention

| Claim | Holds? | Evidence |
|---|---|---|
| The model follows order words at all | yes | right on 87% [86%, 88%] of order questions (chance 50%); if this row fails, the rows below say little |
| Inputs encoded apart lose their order, not their content | yes | two inputs: order accuracy -37% [-40%, -33%], content accuracy +0% [+0%, +2%] |
| One borrowed mark brings it back | yes | two inputs: order accuracy +22% [+19%, +26%] over encoding apart, with nothing recomputed |
| Longer lists need counted marks | **NO** | 4 and 8 inputs: counted marks against one mark -2% [-4%, -1%] |

| Condition | Order margin | Order accuracy | Order-free accuracy | Share of intact |
|---|---|---|---|---|
| R1E1F1 | 2.98 [2.90, 3.07] | 0.87 [0.86, 0.88] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| R0E1F1 | 0.22 [0.19, 0.24] | 0.53 [0.53, 0.54] | 1.00 [1.00, 1.00] | 0.07 [0.06, 0.08] |
| unrelated input | 3.10 [3.01, 3.18] | 0.88 [0.87, 0.89] | 1.00 [0.99, 1.00] | 1.04 [1.02, 1.06] |
| attention cut | 2.23 [2.15, 2.31] | 0.80 [0.78, 0.81] | 1.00 [1.00, 1.00] | 0.75 [0.73, 0.76] |

| Which input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 0.90 [0.87, 0.92] | 0.66 [0.64, 0.69] | 0.58 [0.56, 0.60] |
| together + labels | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| apart | 0.53 [0.50, 0.55] | 0.49 [0.48, 0.51] | 0.51 [0.49, 0.53] |
| apart + labels | 0.51 [0.50, 0.52] | 0.49 [0.48, 0.50] | 0.52 [0.50, 0.54] |
| apart + one mark | 0.75 [0.71, 0.79] | 0.59 [0.57, 0.61] | 0.57 [0.56, 0.59] |
| apart + one mark + labels | 1.00 [0.99, 1.00] | 0.73 [0.72, 0.75] | 0.72 [0.70, 0.75] |
| apart + counted marks | 0.75 [0.71, 0.79] | 0.57 [0.55, 0.59] | 0.55 [0.53, 0.56] |
| apart + counted marks + labels | 1.00 [0.99, 1.00] | 0.92 [0.90, 0.94] | 0.89 [0.87, 0.91] |

| Any input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 0.99 [0.98, 1.00] | 1.00 [1.00, 1.00] | 0.97 [0.95, 0.99] |
| together + labels | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.99 [0.97, 1.00] |
| apart | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.99 [0.98, 1.00] |
| apart + labels | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.99 [0.98, 1.00] |
| apart + one mark | 0.99 [0.98, 1.00] | 1.00 [1.00, 1.00] | 0.99 [0.97, 1.00] |
| apart + one mark + labels | 0.99 [0.98, 1.00] | 1.00 [1.00, 1.00] | 0.98 [0.96, 1.00] |
| apart + counted marks | 0.99 [0.98, 1.00] | 1.00 [1.00, 1.00] | 0.98 [0.96, 1.00] |
| apart + counted marks + labels | 0.99 [0.98, 1.00] | 1.00 [1.00, 1.00] | 0.98 [0.96, 1.00] |

## Qwen3.5-9B, squad

| Claim | Holds? | Evidence |
|---|---|---|
| The model follows order words at all | yes | right on 73% [71%, 74%] of order questions (chance 50%); if this row fails, the rows below say little |
| Necessary | yes | switching off all three routes leaves 3% of the order signal [2%, 3%]; order-free accuracy changes by -1% |
| Free of content | yes | starting input 2 from the state of an unrelated input keeps 101% [99%, 104%] of the order signal |
| Sufficient | yes | giving the model the state of the reversed order turns the signal to -77% [-78%, -75%] (-100% = full reversal) |
| Not positions | yes | swapping rotary positions instead leaves 89% [88%, 90%] |
| The carried state alone gives no order | yes | without marks and overwriting, fading alone leaves 0.10 nats [0.08, 0.11] of 1.54 |
| Strength erodes order | yes | each doubling of the older memory's strength changes the order signal by -0.15 nats [-0.17, -0.14] |
| Inputs encoded apart lose their order, not their content | yes | two inputs: order accuracy -25% [-30%, -21%], content accuracy -2% [-4%, +1%] |
| One borrowed mark brings it back | yes | two inputs: order accuracy +12% [+9%, +16%] over encoding apart, with nothing recomputed |
| Longer lists need counted marks | **NO** | 4 and 8 inputs: counted marks against one mark -1% [-3%, +1%] |

| Condition | Order margin | Order accuracy | Order-free accuracy | Share of intact |
|---|---|---|---|---|
| R1E1F1 | 1.55 [1.47, 1.64] | 0.73 [0.71, 0.74] | 0.87 [0.85, 0.89] | 1.00 [1.00, 1.00] |
| R1E1F0 | 1.15 [1.08, 1.22] | 0.70 [0.69, 0.72] | 0.87 [0.85, 0.89] | 0.74 [0.72, 0.76] |
| R1E0F1 | 1.47 [1.39, 1.55] | 0.70 [0.69, 0.72] | 0.86 [0.84, 0.88] | 0.95 [0.93, 0.97] |
| R1E0F0 | 0.56 [0.52, 0.60] | 0.60 [0.58, 0.61] | 0.72 [0.70, 0.74] | 0.36 [0.34, 0.38] |
| R0E1F1 | 0.10 [0.09, 0.12] | 0.51 [0.50, 0.52] | 0.86 [0.84, 0.88] | 0.07 [0.06, 0.08] |
| R0E1F0 | 0.05 [0.03, 0.06] | 0.50 [0.50, 0.51] | 0.88 [0.86, 0.90] | 0.03 [0.02, 0.04] |
| R0E0F1 | 0.10 [0.09, 0.11] | 0.51 [0.51, 0.52] | 0.86 [0.84, 0.88] | 0.07 [0.06, 0.07] |
| R0E0F0 | 0.04 [0.03, 0.05] | 0.50 [0.49, 0.50] | 0.86 [0.84, 0.88] | 0.03 [0.02, 0.03] |
| unrelated input | 1.57 [1.48, 1.65] | 0.74 [0.72, 0.75] | 0.88 [0.86, 0.90] | 1.01 [0.99, 1.04] |
| position swap | 1.38 [1.30, 1.46] | 0.72 [0.71, 0.74] | 0.88 [0.86, 0.90] | 0.89 [0.88, 0.90] |
| attention cut | 1.03 [0.97, 1.10] | 0.68 [0.66, 0.69] | 0.89 [0.87, 0.90] | 0.66 [0.65, 0.68] |
| attention cut + routes off | 0.02 [0.01, 0.03] | 0.49 [0.49, 0.50] | 0.85 [0.83, 0.88] | 0.01 [0.01, 0.02] |
| transplant marks | -0.30 [-0.33, -0.27] | 0.43 [0.42, 0.43] | 0.85 [0.83, 0.87] | -0.19 [-0.21, -0.18] |
| transplant carried state | 0.42 [0.37, 0.47] | 0.57 [0.56, 0.59] | 0.86 [0.84, 0.88] | 0.27 [0.24, 0.30] |
| transplant both | -1.19 [-1.26, -1.12] | 0.28 [0.27, 0.30] | 0.89 [0.86, 0.90] | -0.77 [-0.78, -0.75] |

| Word | Marks | Overwriting | Fading |
|---|---|---|---|
| primacy | 1.02 | -0.00 | -0.17 |
| recency | 1.11 | 0.26 | 0.80 |
| earlier | 0.61 | -0.11 | -0.27 |
| earliest | 1.14 | 0.07 | -0.08 |
| first | 1.19 | 0.02 | -0.10 |
| former | 1.13 | 0.00 | -0.22 |
| last | 0.79 | 0.28 | 0.81 |
| later | 1.45 | 0.29 | 0.92 |
| latter | 1.64 | 0.29 | 0.83 |
| most recent | 0.58 | 0.16 | 0.63 |

| Three inputs | Accuracy |
|---|---|
| first | R1E1F1 | 0.66 [0.63, 0.69] |
| first | R0E1F1 | 0.43 [0.41, 0.46] |
| first | R0E0F0 | 0.43 [0.40, 0.45] |
| second | R1E1F1 | 0.63 [0.60, 0.65] |
| second | R0E1F1 | 0.45 [0.43, 0.47] |
| second | R0E0F0 | 0.50 [0.48, 0.52] |
| third | R1E1F1 | 0.72 [0.69, 0.76] |
| third | R0E1F1 | 0.59 [0.56, 0.62] |
| third | R0E0F0 | 0.53 [0.51, 0.55] |
| last | R1E1F1 | 0.73 [0.70, 0.77] |
| last | R0E1F1 | 0.58 [0.55, 0.61] |
| last | R0E0F0 | 0.56 [0.53, 0.58] |

| Which input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 0.77 [0.73, 0.80] | 0.57 [0.55, 0.60] | 0.53 [0.50, 0.55] |
| together + labels | 0.88 [0.85, 0.91] | 0.89 [0.87, 0.90] | 0.86 [0.84, 0.89] |
| apart | 0.51 [0.49, 0.54] | 0.48 [0.46, 0.51] | 0.50 [0.47, 0.53] |
| apart + labels | 0.51 [0.48, 0.53] | 0.49 [0.47, 0.51] | 0.51 [0.48, 0.54] |
| apart + one mark | 0.63 [0.60, 0.66] | 0.54 [0.52, 0.56] | 0.51 [0.48, 0.54] |
| apart + one mark + labels | 0.86 [0.83, 0.89] | 0.62 [0.60, 0.65] | 0.64 [0.61, 0.67] |
| apart + counted marks | 0.63 [0.60, 0.66] | 0.52 [0.50, 0.54] | 0.51 [0.48, 0.53] |
| apart + counted marks + labels | 0.86 [0.83, 0.89] | 0.74 [0.71, 0.76] | 0.62 [0.59, 0.65] |
| apart, last state only | 0.52 [0.50, 0.54] | 0.51 [0.48, 0.53] | 0.53 [0.51, 0.56] |
| apart, last state only + labels | 0.51 [0.48, 0.53] | 0.52 [0.49, 0.54] | 0.55 [0.52, 0.57] |
| apart, last state only + one mark | 0.65 [0.62, 0.68] | 0.53 [0.50, 0.55] | 0.53 [0.50, 0.56] |
| apart, last state only + one mark + labels | 0.85 [0.82, 0.88] | 0.63 [0.61, 0.66] | 0.66 [0.64, 0.68] |

| Any input: accuracy by number of inputs | 2 | 4 | 8 |
|---|---|---|---|
| together | 0.93 [0.90, 0.96] | 0.94 [0.90, 0.96] | 0.96 [0.93, 0.98] |
| together + labels | 0.92 [0.89, 0.95] | 0.93 [0.89, 0.96] | 0.94 [0.91, 0.97] |
| apart | 0.92 [0.88, 0.95] | 0.84 [0.80, 0.89] | 0.81 [0.76, 0.85] |
| apart + labels | 0.92 [0.89, 0.95] | 0.84 [0.80, 0.89] | 0.82 [0.78, 0.87] |
| apart + one mark | 0.92 [0.89, 0.95] | 0.89 [0.85, 0.93] | 0.91 [0.87, 0.94] |
| apart + one mark + labels | 0.92 [0.88, 0.95] | 0.88 [0.83, 0.92] | 0.85 [0.81, 0.90] |
| apart + counted marks | 0.92 [0.89, 0.95] | 0.93 [0.89, 0.95] | 0.94 [0.90, 0.96] |
| apart + counted marks + labels | 0.92 [0.88, 0.95] | 0.93 [0.89, 0.96] | 0.94 [0.90, 0.96] |
| apart, last state only | 0.90 [0.85, 0.94] | 0.80 [0.75, 0.84] | 0.77 [0.71, 0.81] |
| apart, last state only + labels | 0.89 [0.84, 0.93] | 0.79 [0.74, 0.83] | 0.77 [0.72, 0.82] |
| apart, last state only + one mark | 0.92 [0.88, 0.95] | 0.88 [0.84, 0.92] | 0.85 [0.81, 0.90] |
| apart, last state only + one mark + labels | 0.92 [0.89, 0.95] | 0.85 [0.81, 0.90] | 0.85 [0.81, 0.90] |

```
