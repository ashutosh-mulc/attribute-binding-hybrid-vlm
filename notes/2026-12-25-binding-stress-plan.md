# Where does attribute binding break? Stress plan (25 Dec 2026)

For the agent that writes the code and runs the experiments. Designed by Claude Opus 5.6.

**Nothing here is pre-registered and nothing here has run.** Thresholds are proposals made before any run. Each experiment
still needs its folder, README, configs, gate entry and rule script before its first run ([CLAUDE.md](../CLAUDE.md)).
This file is complete on its own. It assumes the repository at commit `8537f7f` and no later change.
Reserved here: experiments E041 to E046, gates G40 to G46, scene seeds 7000 to 9999.

## 1. Short version

- **We already have a failure to trace.** Qwen3.5-0.8B often says yes to a caption with the two colours swapped. It
  depends on the **shapes**, not the colours: 98% of cross and square pictures, 0% of circle and triangle pictures.
- **On the same pictures it can name the colours.** It accepted the swapped caption on 96 development pictures and named
  both colours correctly on 88 of them. It has the information and its yes contradicts it.
- **One thing can kill this.** If the model cannot tell a cross from a square, this is a shape recognition problem, not a
  binding problem. E041 tests that first. Do not build anything else for images before it is decided.
- **Two architectures.** Every main test runs on Qwen3.5 (hybrid) and on Qwen3-VL (attention only), so we can say whether the
  gated delta memory has anything to do with it. Section 3.1.
- **Then the ladder:** the same test on colours and shapes, everyday objects, people and facts, and abstract concepts.

What it changes for the paper: if E041 passes, the empirical paper can return to its original question, where attribute
binding is lost. If E041 fails, that claim is off the table for these pictures.

## 2. What we know

Computed from the stored scores of E002, E007 and E009, with `scenes.scene(id)` giving the shapes of each picture. The script,
`notes/shape_pair_errors.py`, may not be in your copy, and you do not need it. These are post-hoc
readings, so they are the reason for the plan and not evidence for a paper.

Swapped caption accepted, by shape pair (0.8B, one picture, number of pictures in brackets):

| Shape pair | E007 test | E009 test | E002 dev |
|---|---|---|---|
| cross + square | 98% (44) | 79% (38) | 94% (16) |
| cross + diamond | 92% (50) | 60% (40) | 75% (24) |
| diamond + square | 76% (34) | 85% (40) | 78% (18) |
| cross + star | 62% (42) | 66% (38) | 62% (8) |
| diamond + triangle | 58% (50) | 41% (46) | 67% (24) |
| circle + cross | 53% (36) | 21% (52) | 50% (26) |
| diamond + star, cross + triangle | 29 to 32% | 27 to 29% | 22 to 29% |
| the other 7 pairs | 0 to 6% | 0 to 14% | 0 to 12% |

- The three columns use different scenes. E009 also uses another wording ("the last image").
- The shape pair explains 41 to 55% of the variance in these errors, the colour pair 5 to 12%.
- The six colours are far apart, so this does not show that similar colours are harmless.
- A colour that is not in the picture is accepted 0.2% of the time (E007).
- The right caption still scores higher in 97% of pictures (0.8B, E007). Pairing and strict accuracy therefore hide the failure.
- **The larger models do not fail here.** 2B accepts 0.5 and 1.5% of swapped captions (100 test scenes each), 4B 0 to 1%. At 2B
  and 4B the few errors fall on cross+square, cross+diamond and diamond+square again.

**The gated delta memory is involved, even with one picture.** The math paper's R battery replaced the state after the picture with
the state from before it, just before the question (100 test scenes, seeds 3600-3699, `alone_z`):

| Model | Correct caption accepted | Swapped caption accepted | `H` that is left |
|---|---|---|---|
| 0.8B, normal | 97.5% | 32.0% | |
| 0.8B, state removed | 23.5% | 0.0% | 0.10 |
| 2B, normal | 97.5% | 1.5% | |
| 2B, state removed | 92.0% | **14.5%** (rise 13 points, interval 8 to 18.5) | not computed |
| 4B, normal | 100% | 0.0% | |
| 4B, state removed | 99.5% | 0.5% | 0.54 |

Put beside E004, where swapping in the twin's state changed no preference: the state does **not carry which colour goes with which
shape**, but the model needs it to **use** that information well. Removing it is also a crude cut that can disturb the model in other
ways, so this is a lead and not a finding. E046 tests it.

**The object-count runs (97.5, 91, 86.5 and 84.5% for 2, 4, 6 and 8 objects)** were reported by the user. They are not in
this repository and I have not seen which measure they use. If it is a ranking or a colour question, they do not contradict
the table above. See step 0.

## 3. How every experiment is scored

Each item is a world with two entities and two attributes, plus its twin with the attributes exchanged. Showing both twins
cancels any prior, for example that doctors are cautious.

| Code | Question, for a red cross and a blue square | Right answer |
|---|---|---|
| V+ | Does this image show "a red cross and a blue square"? | yes |
| V- | the same with the colours swapped | no |
| Va | the same with one colour that is not in the picture | no |
| Ve | the same with one shape that is not in the picture | no |
| S+, S-, Sa | one claim: "a red cross", "a blue cross", "a green cross" | yes, no, no |
| Q | What color is the cross? What shape is the red object? | red, cross |
| C | Which is right, (1) or (2)? Both orders | the true caption |

**Main measures**
1. **False yes:** how often V- gets a yes. Report V+, Va and Ve beside it, always.
2. **Binding excess:** false yes on V-, minus the rate expected from shape confusion alone (defined in E041).
3. **Contradiction rate:** among pictures where V- gets a yes, the share where both Q answers are right. Report the share
   among all pictures too.
4. `H`, pairing and strict, as before, for comparison with older runs.

**Rules for all runs**
- A yes is `logit(Yes) - logit(No) > 0`. Save the raw score of every question, not only the decision.
- Bootstrap over worlds, never over questions. A world and its twin stay together. 5,000 resamples.
- A condition is **eligible** only if V+ is at least 90% and Va and Ve are at most 5%. Otherwise the model does not know
  the parts, and the condition says nothing about binding. Report it as not eligible.
- Balance by design: equal counts per pair, both twins, both mention orders, all positions.
- Report every condition that was run, including the ones where nothing broke.

### 3.1 Models, and the second architecture

The user approved a second architecture on 25 Dec. This replaces D15 (Qwen3.5 only) for E041 to E046. Record that in
`DECISIONS.md` before the first run.

| | Qwen3.5 (hybrid) | Qwen3-VL (control) |
|---|---|---|
| Text layers | gated delta and attention, 3 to 1 | attention only |
| Sizes used | 0.8B, 2B, 4B | 2B, 4B (`Qwen/Qwen3-VL-2B-Instruct`, `Qwen/Qwen3-VL-4B-Instruct`) |
| Text layers and width, 2B | 24 layers, 2048 | 28 layers, 2048 |
| Text layers and width, 4B | 32 layers, 2560 | 36 layers, 2560 |
| Vision encoder, 2B and 4B | 24 layers, width 1024 | 24 layers, width 1024 |
| Picture tokens | one per 32 x 32 pixels | the same, with the same resizing and normalisation settings |
| Picture features enter | at the decoder input only | at the decoder input **and** through extra vision features (DeepStack) |
| Licence | Apache 2.0 | Apache 2.0 |
| Revision to pin, 2B | `15852e8c16360a2fea060d615a32b45270f8a8fc` | `89644892e4d85e24eaac8bacfd4f463576704203` |
| Revision to pin, 4B | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | `ebb281ec70b05090aa6165b016eac8ec08e71b17` |

Read from the public model configs on 25 Dec 2026. Check them again when you download.

- **Compare 2B with 2B and 4B with 4B.** There is no Qwen3-VL near 0.8B, and 0.8B is where we know the failure. So 0.8B results
  stand alone and never go into the architecture comparison.
- **Easy pictures cannot separate the architectures.** Qwen3.5 2B and 4B are already at 0 to 1.5% there (section 2). The comparison needs
  harder pictures, so it rests on **E045** and on the filler test in E044. E041 only shows whether the control is as good.
- **Same pictures, same prompts, same dtype** within each pair of models. Use each model's own chat template, with thinking off
  where the template has it. Save the final prompt text.
- **Same picture tokens.** Before each gate, check that both models give the same number of tokens for the same picture.
- **What the comparison can show.** The two families also differ in training data and training, not only in architecture. So:
  - both fail alike: the failure is not specific to hybrids
  - only the hybrid fails: consistent with the gated delta memory, **not proof**. E046 has to show it inside the model
  - only the control fails: the hybrid design is not what hurts
- **Harness work.** `code/qwen/harness.py` loads by model class and reads `text_config.layer_types`, which Qwen3-VL's config does
  not have. Treat all its layers as `full_attention` and skip every recurrent-state function. Put this in a small subclass, so
  that the Qwen3.5 path does not change.
- **Harness gate G40, before any Qwen3-VL number counts:** 20 dev scenes (2000-2019). Repeating a pass and swapping in the same
  picture's own cache give the same scores (limits of D17), V+ is at least 90%, and Va at most 5%.

### 3.2 The architecture rule

For any failing condition, the **gap** is the false yes of Qwen3.5 minus that of Qwen3-VL at the same size, on the same worlds,
with a paired bootstrap over worlds.
- **H1, hybrid is worse:** gap at least 10 points, interval above 0.
- **H2, no difference that matters:** the whole interval lies within 10 points of 0.
- Anything else is undecided. Also undecided if either model is not eligible in that condition, or if both are
  below 5% false yes.

## 4. What we can stress

### 4.1 Bindings, from concrete to abstract

"Both" means picture and text. Text only means it cannot be drawn without adding a new problem.

| Rung | Binding | Example, and the twin swaps the first words | Form | Priority |
|---|---|---|---|---|
| 1 Simple visual | colour and shape | red cross, blue square | both | **first** |
| 1 | size and shape | large circle, small star | both | high |
| 1 | pattern and shape | striped square, dotted circle | both | high |
| 1 | filled or outlined, and shape | filled star, outlined circle | both | medium |
| 1 | border colour and fill colour of one object | red border on blue, blue border on red | both | high |
| 1 | orientation and shape | upright arrow, tilted bar | both | low |
| 1 | brightness and shape | light square, dark circle | both | low |
| 1 | number and shape | two stars, three circles | both | medium |
| 1 | letter or digit and shape | A on the square, B on the circle | both | medium |
| 2 Place and relation | position and shape | square on the left, circle on the right | both | high |
| 2 | who is above whom | square above circle, circle above square | both | high |
| 2 | inside and outside | star inside a circle, circle inside a star | both | medium |
| 3 Everyday objects | colour and object | red cup, blue key | both | **first** |
| 3 | part and object | cup with a red handle, jug with a blue handle | both | medium |
| 3 | state and object | open box, closed door | both | medium |
| 3 | material and object | wooden spoon, metal bowl | text | medium |
| 3 | contents and container | milk in the jug, water in the cup | text | medium |
| 4 People and facts | name and job | Anna is a pilot, Tom is a baker | text | **first** |
| 4 | name and place | Anna lives in Oslo, Tom in Rome | text | medium |
| 4 | owner and object | Anna has the key, Tom has the map | text | high |
| 4 | number and unit or item | 3 kg of rice, 5 kg of flour | text | medium |
| 4 | event and time | the talk is at 9, the lunch is at 12 | text | medium |
| 5 Roles | who did what to whom | Anna paid Tom, Tom paid Anna | text | high |
| 5 | speaker and statement | Anna said yes, Tom said no | text | medium |
| 6 Abstract, stated | trait and person | the cautious doctor, the reckless lawyer | text | **first** |
| 6 | emotion and person | the proud singer, the ashamed actor | text | medium |
| 6 | belief and person | Anna believes the plan is fair, Tom that it is risky | text | medium |
| 6 | property and concept | the old theory is simple, the new one is complex | text | high |
| 7 Abstract, inferred | trait shown by behaviour | the doctor checked twice, the lawyer guessed. Who is cautious? | text | high |

Two traps:
- **Abstract and text-only go together.** Rungs 4 to 7 have no pictures. Comparing a picture rung with a text rung would
  mix up two things. So rungs 1 to 3 also run as text, and the ladder is compared in **text only**.
- **Rung 7 needs a guess as well as a binding.** Keep it apart from rung 6 and never pool them.

### 4.2 Knobs that make binding harder

| Knob | Steps | Why |
|---|---|---|
| **Shape similarity** | cross arm width, square rotation, corner roundness | our strongest lead, and it can be set exactly |
| **Colour similarity** | colour distance in equal steps | tests the "does the model have cones" idea |
| Number of objects | 2, 4, 6, 8, 12 | load |
| Attributes per object | 1, 2, 3 | load inside one object |
| Shared features | distractor shares none, one or both features | classic cause of human binding errors |
| Distance | touching, near, far, overlapping | tokens that cover two objects |
| Object size | 1, 2 or 4 visual tokens wide | resolution |
| Grid alignment | object centred on a token or across an edge | is the error made by the patch grid? |
| Contrast and background | plain, textured, low contrast | perception load |
| Word choice | cross or plus sign, diamond or rhombus | is the word the problem? |
| Question form | yes/no, open, choice, single claim | is the yes/no form the problem? |
| Filler before the question | 0, 200, 1,000 tokens | forgetting in the fixed-size memory |
| Earlier unrelated image | none, one | known to hurt 0.8B |
| Model size | 0.8B, 2B, 4B | 2B and 4B do not fail on easy scenes |
| **Architecture** | hybrid, attention only | is the gated delta memory involved at all? |

## 5. Experiments, in kill order

```
step 0 (no GPU) -> E041 -> E042 -> E046 (trace)
                      \--> E043 (colour)
E044 (ladder, text) can start in parallel with E041
E045 (make 4B fail) after E041
```

Before all of these: the E007 gate must reproduce on the new machine ([project.yaml](../project.yaml)).

### Step 0. Re-read the object-count run, no GPU
Split its stored results by shape pair and by question form, and report false yes on swapped captions. Commit the config, the
result file and which measure 97.5% refers to. If the raw scores were not saved, say so and leave the rerun to E045.

### E041. Is it binding, or can the model not tell the shapes apart?
**This decides whether the rest of the picture work goes ahead.**

- **Arm A, one object.** 6 shapes x 6 colours x 4 positions = 144 pictures. For each, ask all 6 shape names with the right
  colour ("Does this image show a red square?") and once "What shape is this?". This gives `conf(x as y)`, how often
  shape x is accepted as shape y.
- **Arm B, two objects.** 15 shape pairs x 20 worlds x 2 twins = 600 pictures, with every question in section 3.
- **Arm C, words.** The six worst pairs again with "plus sign" for cross and "rhombus" for diamond. V+, V-, Ve only.
- **Binding excess for a pair (x, y):** false yes on V-, minus `min(conf(x as y), conf(y as x))`. The swapped caption is wrong
  about both objects, so shape confusion needs both mistakes. The minimum is the most it can explain.
- **The six worst pairs are fixed now, from section 2:** cross+square, cross+diamond, diamond+square, cross+star,
  diamond+triangle, circle+cross.

| | Rule |
|---|---|
| Gate G41 | dev seeds 2000-2029, 0.8B: V+ at least 90%, Va at most 5%, false yes on V- at least 20%, all scores finite |
| Test | Qwen3.5 0.8B, 2B, 4B and Qwen3-VL 2B, 4B. Seeds 7000-7299, pair = `(seed - 7000) // 20` |
| **B1, binding** | mean excess over the six pairs at least 20 points, interval above 10 (0.8B) |
| **B2, recognition** | upper end of the interval below 10 points |
| Neither | mixed. Report both numbers and ask the user |
| **D1, contradiction** | at least 80% of false-yes pictures have both colours named right, interval above 70% |

- **Architecture:** apply the rule of 3.2 to the six worst pairs at 2B and at 4B. Expect both families near 0. That is not H2,
  because a model that never fails cannot show a difference. Call it undecided unless one family is above 5%.
- **If B2:** stop E042 and the matched-picture part of E046. Report that the yes errors come from shape recognition. Go on with E044.
- **If B1 but not D1:** the binding error is real, but do not say that the model "knows" the answer.
- Check Ve closely. A yes to a shape that is not there points to B2.
- New code needed: a scene sampler that takes the shape pair as input. Do not reject seeds until a pair comes up.

### E042. Turning shape similarity up in exact steps
Needs B1.

- **Path 1, cross to square.** The arm width. `synth.draw_shape` uses `w = r // 3`. Steps `w/r` = 0.15, 0.25, 0.33, 0.5, 0.7. At 1.0 a
  cross **is** a square.
- **Path 2, square to diamond.** Rotation by 0, 15, 30 and 45 degrees.
- **Path 3, square to circle.** Corner radius 0, 0.33, 0.67 and 1 of the half width. This pair is easy today.
- Keep the area constant, because arm width also changes how much colour is visible.
- **Keep only steps where recognition is intact:** in one-object pictures the right name is accepted at least 95% and the
  other name at most 5% of the time. In between, the name itself is unclear and there is no right answer.
- Gate G42: dev seeds 2030-2049. At least three steps of one path pass the recognition filter.
- Test: 60 worlds per step, seeds 7300-7999. 0.8B, and both families at 2B.
- **S1:** false yes rises with similarity among the steps that pass the filter. Slope interval above 0, and at least 20 points
  between the first and last such step.
- **Why it matters:** a rise while recognition is intact is a binding failure driven by similarity. It also supplies the matched
  pictures that E046 needs.

### E043. Does the model confuse the colours that people confuse?
The "cones" idea. People have three kinds of cone cell. The model has none and only gets RGB pixels, so its idea of
"similar" need not be ours.

- **Colours:** the 11 basic colour words (red, orange, yellow, green, blue, purple, pink, brown, black, grey, white), 55 pairs.
  Use a mid-tone background so that white, grey and black all stay visible. First check each colour alone: naming at least 95%.
- **Pictures:** 10 worlds per colour pair, for one easy shape pair (circle+triangle) and one harder pair (circle+cross).
- **Three distances for each colour pair:**
  1. human: CIEDE2000 between the two colours
  2. model, picture side: 1 minus the cosine between the visual tokens of one-object pictures, at the decoder input
  3. model, word side: the same between the two colour words
- **Shapes too:** the same with 12 shapes (add heart, pentagon, hexagon, ring, crescent, arrow), 66 pairs. Human distance needs
  human ratings, which we do not have. Use the overlap of the two outlines and call it geometric, not human.
- Gate G43: dev seeds 2050-2069. False yes varies between pairs by more than a shuffled-label baseline.
- Test: seeds 8000-8999, 0.8B and 2B.
- **M1, the model's own geometry wins:** distance 2 or 3 predicts false yes on held-out pairs better than distance 1. The interval
  of the difference is above 0. Resample colours, not pairs, since pairs share colours.
- If no distance predicts anything, report that. The colours in section 2 hint that this is likely for easy shapes.
- **Already published:** Qwen3.5 has human-like colour thresholds, two to three times less sensitive than people
  ([2612.18387](https://arxiv.org/abs/2612.18387)). Our question is about binding errors, not about thresholds.

### E044. The ladder, from concrete to abstract, in text
The same test on every rung, so that the only thing that changes is what is being bound.

- **Six conditions:** colour and shape (1), colour and everyday object (3), name and job (4), who did what to whom (5), trait and
  person, stated (6), trait and person, inferred (7). Other rows of 4.1 only after these.
- **Item:** a short passage with `k` pairs, then the questions of section 3. Example with `k = 2`: "The doctor is cautious. The lawyer
  is reckless."
- **The question must not repeat the passage word for word.** Otherwise the model can match strings. Passage "The doctor is
  cautious", question "Is it true that the cautious one is the doctor?". Fix two templates per rung before the gate.
- **Word lists:** at least 12 entities and 12 attributes per rung, fixed and committed before the gate. Attributes in one item
  must exclude each other (cautious and reckless, not cautious and kind).
- **Prior check:** ask each question with no passage. Report it, and rely on the twins to cancel it.
- **Load:** `k` = 2, 4, 8, 16. On dev, pick the smallest `k` where the average false yes over all rungs is at least 15%, and
  use it for every rung. If none reaches that, test `k = 16`, report that text binding holds, and stop.
- Gate G44: 30 items per rung, item seeds 9000-9179. At least four rungs eligible, always including rung 1.
- Test: 150 items per rung, item seeds 9200-9999 plus 100 more to reserve in the README. Both families,
  all sizes. Filler of 0 and 1,000 tokens, since a fixed-size memory should suffer more from filler than attention does.
- **A1, abstract is harder:** false yes on rung 6 is higher than on rung 1, difference at least 10 points, interval above 0.
- **A2, inference costs more:** the same for rung 7 against rung 6.
- **A3, the hybrid forgets more:** the rise in false yes from 0 to 1,000 filler tokens is larger in Qwen3.5 than in Qwen3-VL at the
  same size, difference at least 10 points, interval above 0.
- **Picture against text:** run rungs 1 and 3 as pictures too, with the same worlds. Report as a separate comparison.
- Everyday objects for the picture version: draw simple icons in code (cup, key, fish, house, tree, car, hat, bell). No
  downloaded images. Any dataset needs a licence check and the user's yes.

### E045. What makes the larger models fail?
**This also carries the architecture comparison,** because the easy pictures cannot.

4B gets everything right on easy scenes. A paper about a 0.8B model alone is weak, so this looks for a failure at 4B.
Run the same dev sweep on Qwen3-VL-4B, and on both 2B models.

- **Sweep on dev, one knob at a time** from a base of four objects, using the six worst pairs: number of objects (4, 8, 12),
  attributes per object (1, 2, 3), shared features (0, 1, 2), object size, distance, contrast. 20 worlds per setting.
- Gate G45: at least one eligible setting has false yes on V- of 15% or more in either 4B model.
- **Pick settings by the average of the two 4B models**, not by the hybrid alone. Choosing where the hybrid is worst would build the
  architecture gap into the choice.
- **Test only the settings that pass**, up to three, 200 fresh worlds each. Report the whole dev sweep, not only the ones that
  broke, because picking the worst of many settings always finds something.
- Reserve new seeds for this in its README, from 10000 up.
- If the gate fails: 4B binds in all our settings. Then the claim is about small models, and it must say so.

### E046. Where does the wrong yes come from?
Your original question: attention, the gated delta memory, or the layers. The matched pictures need B1 and S1. The delta-state condition does not.

- **Matched pictures from E042.** Same colours, places and question. Only the arm width differs, so the **right answer is the same**
  while the model answers one correctly and the other wrongly. Any transfer is then about the error and not about the scene.
- **Swap one part at a time** from the good picture into the bad one, before the question is read:
  1. visual tokens at the decoder input (the reference, must move everything)
  2. attention keys and values, all layers, then each layer
  3. keys only, values only
  4. gated delta matrices and convolution buffers, all layers, then each block
- Also swap the other way, from bad to good.
- **Measure:** share of the gap in the V- score that each swap moves. 0 is no effect, 1 is the full gap.
- **Control:** the same swaps for the colour question Q, which is right on both pictures. A part that moves only V- is about using the
  information. A part that also moves Q is about having it.
- **On Qwen3-VL, step 1 must also swap the DeepStack features,** or part of the picture stays behind. Step 4 does not apply.
- **Compare the families:** does the error sit in attention in both, at a similar relative depth? If the hybrid's delta memory
  carries at least 20% of the score gap, that is direct evidence that the architecture matters.
- Reuse `code/qwen/g3.py` (channel swap) and `paper_math/experiments/s_battery.py` (keys, values, layers).
- Gate G46: 30 matched pairs from the E042 dev scenes. The visual-token swap moves at least 90% of the gap. Identity limits as in D17.
- Test: 200 matched pairs, seeds reserved in the README.
- **T1, one part carries it:** a part moves at least 60% and its rival at most 20%, both intervals clear of 40%.
- **Known already:** attention carries which colour goes with which shape, and the gated delta memory does not (E004). Yet removing the
  delta state damages the yes/no answer, by a different amount at each size (section 2). So expect **two roles**: attention holds the
  pairing, the delta memory helps to use it. The new parts would be which layer, and why Q is right when V- is wrong.
- **Extra condition, to test the second role:** ask V+, V- and Q with the delta state (a) normal, (b) from before the picture, (c) from
  another unrelated picture. If (b) hurts and (c) does not, the model needs *a* state from a picture, not this picture's content.
  Run it at 0.8B, 2B and 4B. **T2:** at 2B, (b) raises false yes by at least 10 points, interval above 0, on fresh seeds.
- A swap shows which part carries the difference. It does not show that this part is broken. Write it that way.

## 6. What each result would mean

| Result | What we could claim |
|---|---|
| E041 B1 and D1 | A small hybrid model accepts wrong pairings that its own answers contradict, and shape similarity sets how often |
| plus E042 S1 | Binding fails with similarity even when each shape is recognised |
| plus E046 T1 | And this is the part of the model that carries the error. This is the original question answered |
| plus E045 at 4B | It is not only a small-model problem. **This is what makes it a main-track claim** |
| 3.2 H1 with E046 | The hybrid design makes binding worse, and we can point to the part. The strongest version of your question |
| 3.2 H2 | The failure is shared by both designs. Still useful, but then do not frame the paper around hybrids |
| E044 A1 | The same failure grows from concrete to abstract. A broader paper, possibly a separate one |
| E041 B2 | No binding failure in these pictures. Only the ladder and E045 are left |

I cannot promise a breakthrough. The strongest version is the first four rows together, plus a clear answer on architecture.

## 7. Close prior work

I read these pages through a fetch tool on 25 Dec, not every appendix. Do a proper novelty search before writing claims.

| Paper | What it already has | What it does not have |
|---|---|---|
| [Campbell et al. 2411.00238](https://arxiv.org/abs/2411.00238) | shared features between objects cause errors in several large models | similarity in graded steps, tracing |
| [SABER 2610.22602](https://arxiv.org/abs/2610.22602) | 2 to 10 objects, colours, materials, patterns, multiple choice | similarity, abstract concepts, a causal test |
| [Auto-Comp 2602.02043](https://arxiv.org/abs/2602.02043) | large gap between swapped captions and mixed-up ones, 2 and 3 objects | asking and checking on the same picture |
| [InstaBind-Lite 2608.16805](https://arxiv.org/abs/2608.16805) | wrong colours copied from neighbouring objects of the same class, in photos | shape similarity, a mechanism |
| [Legible Failures 2609.11216](https://arxiv.org/abs/2609.11216) | **closest idea:** the right binding can be read inside a text model whose answer is wrong | pictures, similarity, hybrid models |
| [ColorBench 2504.10514](https://arxiv.org/abs/2504.10514) | colour perception, reasoning and robustness | binding as such. Licence not checked, so do not use its data |

So **object count alone is not new**. The open space seems to be graded similarity, the contradiction on one picture, and
tracing it in a hybrid model.

## 8. Order and time

The ARR deadline is 4 January 2027.

1. **First:** hardware check, step 0, E041 on Qwen3.5. Write the Qwen3-VL harness and pass G40 meanwhile, then E041 on Qwen3-VL and
   the E045 sweep on both families. The delta-state condition of E046 needs no matched pictures, so it can run now too. Nothing else for pictures until E041 is decided.
2. **In parallel, if there is a free GPU:** the E044 word lists, templates and gate.
3. **Then:** E042 and the E045 test.
4. **Then:** E046. After that E043, which is interesting but not needed for the main claim.

**Decision point: 28 December.** If E041 gives B1 and either E042 or E045 has worked, rebuild the empirical paper around binding. If
not, submit the input-order paper as it is and take this to a later deadline.

Size of E041: arm B is 600 pictures with about 14 questions, so some 8,400 short questions per model. E004 ran about 7,000 short
continuations in 568 s on a T4 with the 0.8B model. Measure the real speed in the gate.

## 9. Checklist for the agent

- [ ] Write README, configs, gate entry and `scripts/e0NN_rules.py`, and commit them, **before** the first run
- [ ] Copy the rules above into the README. Change a threshold only before the run, and say why
- [ ] Never reuse seeds 2000-2149 for a test. They are dev
- [ ] Save raw scores per question, the scene parameters and the text of every prompt
- [ ] Report the eligibility numbers (V+, Va, Ve) in every table
- [ ] A failed gate is a result. No reruns with other seeds
- [ ] Look at 20 rendered pictures by eye before each gate
- [ ] Stop and ask the user at: E041 "neither", any new dataset, any model other than Qwen3.5 and Qwen3-VL 2B and 4B, 28 December

## 10. Decisions

1. **Second architecture: approved** by the user, 25 Dec 2026. Qwen3-VL 2B and 4B is Claude's choice of model (section 3.1).
2. **Open: the ladder.** Part of this paper, or its own? Recommended: its own, unless E044 is very clear.
