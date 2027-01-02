# How the examples in the paper are chosen

Written on 2 January 2027, 03:10 IST, before any photograph or paragraph of these items was looked at.

- **Model and runs.** Qwen3.5-4B, the largest model with a stored answer for every question after a reset. Photographs: run E075 (`e021_4`), 300 test pairs. Paragraphs: run E024 (`main_4b`), 300 test pairs.
- **Item.** The pair in its stored order (input 0, then input 1). Question about the *first* input, asked twice: with the sentence or phrase of input 0 (right answer yes) and with that of input 1 (right answer no). An answer is the sign of the stored log-odds of yes against no.
- **Groups**, each shown with its count over all 300 items:
  1. *Typical failure*: both answers right in the usual state, both wrong after a reset.
  2. *Reset with a smaller effect*: both right in the usual state, at least one still right after a reset.
  3. *Borrowed state does not repair*: both right in the usual state, at least one wrong with the state of an unrelated input.
  4. *Error of the model itself*: at least one answer wrong in the usual state.
- **Choice.** The first items of each group in test order: three of group 1, one of each other group (if it has any).
- **Skips.** An item is skipped only if a photograph shows a recognisable person or a readable licence plate or private address. Every skip is listed below.
- **Figure 1** shows one item of group 1. It is an illustration and is chosen for short sentences and clear photographs. The caption says that it is one test item.

## Change after the counts, before any item was looked at (2 January 2027, 03:25)

Group 1 is not the typical case. On photographs it holds 129 of 300 items and group 2 holds 148. On paragraphs they hold 23 and 275. So group 1 is now called *both answers turn* and group 2 *one answer turns*, and the choice follows the counts: on photographs two items of each of these, on paragraphs one of group 1 and two of group 2, and one item of groups 3 and 4 each. The first items in test order, as before. The counts stand in the figure.

## Skipped items

- Photographs, pair 100 (first of group 1): `test_03880.jpg` shows a toy of a protected film character. The licence of the photograph does not settle the use of the character. This reason was not in the rule above. It was added when the photograph was seen.

## Result

- Figure 1: pair 345 (cat, backhoe loader), state of an unrelated image from pair 346.
- Figure 2: pair 337 (fire truck first, then the wooden house). It only illustrates the routes. Its answer is the model's own in the usual state.
- Photographs: pairs 102, 106 (both answers turn), 103, 104 (one answer turns), 108 (borrowed state does not repair), 101 (own error).
- Paragraphs: pairs 41, then 31 and 32, then 30, then 63. Pair 30 is the first of groups 2 and 3 and stands for group 3.
- Code: `paper/make_examples.py`. An answer is yes if its log-odds are above 0.

Changed on 2 January 2027: Figure 1 now shows the shares of the four routes for two models. Its two photographs (pair 345) are only examples, and no answer to this pair is shown any more.
