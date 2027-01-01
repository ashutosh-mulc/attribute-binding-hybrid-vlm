# Control runs, registered on 1 January 2027 before the first run

New file `src/order_in_state/control.py`. No other file changes. Same pairs, questions and words (*first*, *last*) as the run of all combinations, 200 pairs, float32.

## 1. Does removing the marks only damage the inputs?

The paper finds that without marks less of the order signal is left than the midpoint between the usual pass and the pass with exchanged marks, and calls this gating.
A reviewer notes that any harm done by the edit would look the same. On photographs, content questions suffer at 4B and 9B when the second input reads the state after the chat prefix.

Control: **both inputs read the state that one and the same unrelated input leaves** (`foreign`). This also treats the two alike, so it also removes the marks, but each input has a realistic past. The question's state is that of the usual pass (`kept`), for content also the recomputed one (`free`).

- **Code check:** putting every token's own entries back must give the usual answer. If the largest difference exceeds 0.05 logits, the run is not read.
- **Content kept:** accuracy on content questions under `foreign free` at most 5 points below the usual pass, lower end of the interval above -10 points.
- **Gate:** signal under `foreign kept` minus the midpoint of the usual pass and the pass with exchanged marks, both measured in this run. Holds if the interval lies below zero.

What follows for the paper:
- Gate holds and content is kept: gating is not damage in that row. 
- Content kept, no gate: the word gating is dropped for that row, and from the abstract if this happens on photographs at 4B or 9B.
- Content not kept: the row cannot tell. The paper says so.

## 2. Is one shared shift in the stored entries enough?

So far this was tested on drawn scenes after a reset, which also takes the first input out of the question's state. There even an image's own entries gave back only half of the word use. Here the question keeps its usual state, so own entries give back everything, and a shared shift can be judged by itself.

`shift`: marks removed, question's state kept, and the question sees the second input's keys and values moved by one vector per layer and head, the average change over the other half of the pairs. `random`: random vectors of the same length. Rule of the paper: restores at 0.75 or more of the signal (interval above 0.65) with at most 10 points fewer pairs right for both words, does not restore at 0.25 or less (interval below 0.35), partial in between.

## 3. Does an average past work on photographs and paragraphs?

`mean free`: the second input reads the average state that 200 first inputs of the other half leave. Same rule.

Order of importance: photographs at 4B and 9B, then paragraphs at 4B and 9B, then 0.8B and 2B.
