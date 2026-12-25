# DECISIONS log — Idea 07 → ACL paper

## 2026-11-27 D0. Repositioning after literature check
- The proposal's headline diagnostic ("binding linearly present in each modality, lost cross-modally")
  is PRIOR ART: Koishigarina, Uselis & Oh, ICLR 2026 (LABCLIP, arXiv 2502.03566); extended by
  Uselis et al. ICML 2026 (arXiv 2605.31503, additive decomposition + binding-function complexity) and
  Huang et al. ICML 2026 (arXiv 2606.03976, information-theoretic binding; CLS holds <50%).
- DCSM (Kang et al., ICCV 2025) proves cosine-space impossibility results and scores on dense maps.
- New positioning: *where* and *why* the bound signal is lost — (i) geometry: principal angles between
  image-side and text-side binding subspaces vs concept subspaces; energy-vs-angle decomposition of the
  swap margin; (ii) weights: spectrum of the projection heads vs binding directions; (iii) linguistics:
  syntactic frame, dependency distance, linear order, causal (CLIP) vs bidirectional (SigLIP) text towers,
  dependency-aligned "binding heads" with causal ablation; (iv) a closed-form read-out fitted on
  COCO images disjoint from SugarCrepe with parser-generated swaps.
- Constraint: CPU-only sandbox (2 cores, 7 GB). Gated datasets (Winoground, ColorSwap) unavailable.
  Benchmarks: synthetic (ours), SugarCrepe (7 splits), SugarCrepe++ (5 splits, paraphrase), ARO VG-Attribution.
  Models: OpenAI CLIP B/32, B/16, L/14; LAION B/32; MetaCLIP B/32; SigLIP B/16; SigLIP2 B/16.
- Manual hookable forward (code/lib.py) matches HF features to <5e-6 for all 7 models.

## G0 (synthetic, clip-b32) pre-registered checks
- G0a replication: cross-modal swap acc (prenominal frame) < 0.60 while image and text unimodal
  binding probes > 0.90.
- G0b geometry: mean cos^2 of principal angles between image and text *binding* subspaces (k=8)
  is < 1/3 of the same quantity for *concept* subspaces. If it fails, the story pivots to an
  energy explanation (|Delta_t| small) rather than misalignment.
- G0c frames: text-side swap energy |Delta_t| differs across frames by > 25% (relative) for CLIP.

## G0 results (2026-11-27 16:20)
- G0a PASS (all CLIP B models): swap acc ~0.50, replace ~0.99; image twin probe 0.95-0.96.
- G0b PASS: binding subspace cos^2 (k=8) 0.034-0.040 vs concept 0.35-0.43 (random 0.016).
- G0c PASS: |dT| prenominal 0.23 vs postnominal frames 0.11-0.13.
- CORRECTION D1: the apparent "text binds only prenominal" result was a probe-regularisation artefact.
  With standardised features binding is decodable at >=0.99 in every frame, before AND after the projection.
  Re-framed as *information vs salience*: frame/dependency distance modulates the ENERGY of binding in the
  metric used for matching (cosine), not its presence. Report both probes, define them explicitly.
- Probe = twin probe (scene + colour-swapped twin; BoW ceiling exactly 0.5; verified with one-hot BoW control).

## Later decisions (2026-11-27 evening)
- D2 Projection heads: equal gain for binding/concept in all frames -> NOT the locus (negative, reported).
- D3 Text dependency heads (CLIP B/32): knock-out no worse than random -> distributed (negative). SigLIP B/16: top-4 knock-out
  collapses binding (0.92->0.64) and SugarCrepe swap-att (0.72->0.61); the layer-1 pair alone reproduces it (positive).
- D4 Frame transfer: text binding direction construction-specific; prenominal read-out -> postnominal at chance (CLIP family).
- D5 Repair: closed-form one-step estimator is a NEGATIVE result (hurts add/paraphrase/retrieval); LABCLIP-style gives
  +4.4..+10.7 swap-att but -3.6..-9.5 paraphrase. COCO maps do not change synthetic binding (two-way non-transfer).
  Gate from proposal (+8 swap-att, <=1 replace loss) FAILED for closed form; reported honestly.
- D6 Recency claim on SugarCrepe dropped (non-monotone). SC++ predicative vs attributive: mixed, n=39, reported as underpowered.
- D7 Dependency-distance: S-probe monotone in all models; raw energy monotone only for OpenAI CLIP. Text states this.
- D8 CLIP L/14: real benchmarks without fitting set (compute); no repair for L/14.

## 2026-12-19 D9. Draft choice: pursue overleaf_newwriteup/ (v2); retire paper/ (v1)
- Compared the two drafts as ACL submissions. Neither is acceptable as is.
- CHOSEN: overleaf_newwriteup/acl_main.tex (joint patch selection / calibration-ceiling story). Reasons: a positive,
  causal, controlled result (shuffling only the colour map drops pairing to chance; margin bound from spatial ranges);
  external ColorSwap evaluation with no fitting (+31.9..+42.0 strict points); bootstrap intervals throughout; it already
  corrects the v1 overclaims listed below.
- DROPPED: paper/ (salience-angle geometry story). Its headline ("the bottleneck is angular") restates chance accuracy
  through the identity G = |dI||dT|cos(theta). It overclaims against its own numbers: binding subspaces called "as
  aligned as random" (table: 2-3x random); G>0 called the Winoground group criterion (Winoground needs all four
  comparisons); the ridge map called a "rotation"; the SigLIP head ablation called binding-specific although
  replacement accuracy also drops (0.88 -> 0.82). Its repairs are mostly negative, and it is close to LABCLIP and
  Uselis et al.
- CARRY OVER from v1: clear prose and an explicit contributions list; the construction battery and dependency-distance
  analysis (ACL fit). The seven-model study stays in v2's appendix; code/, results/ and figs/ are kept and still back it.
- OPEN RISKS for v2:
  1. Provenance: v2's follow-up results (H100 studies, ColorSwap, additive grid) and their analysis code are NOT in this
     repo, and the data/ folder its PGFPlots figures read is missing (the PDF builds with errors and empty figures).
     Recover these before any rewrite.
  2. Novelty: the H/A/B decomposition and calibration ceiling come from Anudeep & Poddar (arXiv 2611.30538); shared vs
     independent support from ConstraintBind (Zhou et al., arXiv 2611.00784); pairing = GroupMatch (Zhu et al., ICLR 2026).
     The contribution must be stated against these.
  3. The title is still v1's; the intro has no contributions list; the prose is choppy and heavily hedged.
  4. Natural-image evidence is exploratory (SugarCrepe gains come from an exploratory subset; ColorSwap is scored on the
     full collection, not the official test split). The method fails beyond colour (strict: pattern 29-48%, size 4-18%).
- paper/ removed from the repo on 2026-12-19 by moving it to the macOS Trash (this repo has no git history).

## 2026-12-19 D10. paper/ restored; draft choice reopened
- paper/ moved back from the Trash (all 21 files). Both drafts are in the repo again.
- Reason: a second review favoured paper/ (geometry + syntax story) for ACL on narrative, model coverage and ACL fit,
  and v2's follow-up results/data (D9 risk 1) have still not been located.
- D9's choice is on hold until the user decides. Whichever draft is chosen, D9's list of v1 overclaims still has to be fixed.

## 2026-12-19 D11. Redesign: one new paper on Qwen3.5 ("Present but Unreadable"); both CLIP drafts become sources
- Scope: drop CLIP dual encoders as the subject. Study ONE family, Qwen3.5 (open, early-fusion VLM; decoder =
  repeating [3x Gated DeltaNet -> 1x gated softmax attention]). Question kept from paper/: binding is present in
  the representation, so where/why is it lost? Answer to prove and test: the text side reads visual tokens through
  two channels; softmax selection dilutes as Theta(1/N) in competing visual tokens (fixed by log-N logit scaling);
  the Gated DeltaNet state loses it by decay over tokens written after the objects.
- Target: ACL 2027 via ARR January 2027, deadline 4 Jan 2027 AoE (scoped version). Compute: Kaggle only.
- Plan: ~/.claude/plans (approved 2026-12-19); experiment gates in experiments/design.md, ledger experiments/gates.yaml.
- Reused: swap-quadruple H/A/B framework + joint-selection bound (overleaf_newwriteup), renderer (code/synth.py),
  twin probe (code/bprobe.py), syntax battery (paper/). Old CLIP results -> appendix as the late-fusion limit.
- G0a (theory numerics) passed. Refinements: P1 (binding-blind) holds for the raw linear read only; the Gated
  DeltaNet output gate is a second-order binding route (P1b). P4 pure decay needs background keys orthogonal to
  object keys; correlated keys distort the read.

## 2026-12-19 D12. Experiment design revision R1 (external plan review), before any Qwen run
- N-scaling confound: canvas size changes the encoder's input as well as the decoder's token count. Primary
  dilution test is now arm D: blank extra images before/after the target image (target tokens bit-identical,
  checked in G0b c6); canvas growth (arm E) is secondary and never gates the mechanism. N = logged post-merge
  token count.
- DeltaNet: G2b now measures binding retained in the recurrent state (probe / crossed read on the state), and logs
  the raw read S·q vs output-gate route separately; prod(alpha) is logged only, not evidence.
- "Present": probes test held-out shape pairs; readout-position probe (answer token) compared with visual tokens.
- Order: G3 (channel swap) moved before G2. Paired bootstrap over scene IDs everywhere; ratio criterion replaces
  the log-log slope (nonpositive mean H counts as ratio <= 0).
- Framing: claims name a mechanism only after its gate passes; the paper must not depend on both mechanisms.

## 2026-12-20 D13. G0b waived by the user; lessons from its failure applied before G1/G3
- G0b failed one check (c6: target tokens differ by 3.9e-5 when encoded together with a blank 1792-px image; limit
  1e-5); c1-c5 passed. The user waived it ("lets move to G1 and G3 but we should learn from the failure of G0").
- Lessons (experiments/E001-harness/README.md): L1 measure the noise floor and compare like with like before setting
  exactness thresholds; L2 state tolerances in units of the decision (s, H); L3 CPU checks do not certify GPU
  numerics; L4 test the property the next experiment needs (arm D uses per-image encoding, exact by construction).
- Applied: G3's identity check uses the same route on both sides; G1 logs encoding-path sensitivity in s and H and
  prefix independence; G1 probes report both object cells and the whole image.

## 2026-12-20 D14. "Read, not stored" rejected; the before-image effect becomes the lead; G5/G6 pre-registered
- Context: G1 and G2/G2b failed, G3 passed, G4 failed (gates.yaml). The proposed pivot "read, not stored" (binding
  is not in the image tokens; the read builds it) was checked against an external review (2026-12-20) and the prior
  literature, and is rejected:
  - "Not stored" was a measurement artefact: G1's pooled probe cannot see co-located binding (E002 erratum, lesson
    L6). Token-level re-analysis: colour readable from the named object's own cells at 0.94 (held-out shape pairs),
    0.02 from the other object's cells. Binding is stored by co-location and read by selection.
  - Softmax-KV-only reading in Qwen3.5-0.8B is largely anticipated by Shin (arXiv 2612.08134, 1 Dec 2026: zeroing
    the visual KV removes nearly all of the image's gain on reading tasks; zeroing the DeltaNet state keeps most of
    it). G3 adds binding specificity, counterfactual twins and layer 7, so it is incremental.
  - "DeltaNet plays no part" is too strong: in text retrieval the DeltaNet layers build the query
    (Zeng et al., 2611.01909).
- New lead (to be tested, not claimed): the loss of binding when another image comes first (E003: -27% before vs
  -4% after with the same extra keys). No published before/after test was found; cross-image leakage is documented
  only for softmax LVLMs (Park et al. 2508.13744; Lee et al. 2602.01984, whose DelimScaling is included as a
  baseline). E006 pre-registers G5 (which route: DeltaNet state, attention leakage, position) and G6 (a state
  "rewind" at the image boundary as a training-free fix), with a twin-as-earlier-image arm as exploratory.
- Post hoc on dev scenes: whatever G5/G6 show, paper claims need the main tier (test seeds, 4B replication; a
  softmax-only control is a scope question for the user, since the plan is one model family).

## 2026-12-20 D15. One model family stands: Qwen3.5 only, no all-attention control; E007 pre-registered
- The external review (2026-12-20) asked for a softmax-only VLM control. Every Qwen3.5 size checked (0.8B, 2B, 4B,
  9B, 27B, 35B-A3B; public configs, 2026-12-20) has Gated DeltaNet and attention layers in a 3:1 ratio, so such a
  control has to come from outside the family (nearest: Qwen3-VL-2B, all attention). The user decided to stay with
  Qwen3.5 only ("Weren't we working with qwen 3.5"; then approved the Qwen3.5-only run).
- Consequence: the paper claims routes inside a hybrid model, identified by interventions (which state or attention
  route carries an effect), not that hybrids lose more binding than all-attention models. The rewind (earlier image
  visible to the attention layers only) is the within-model counterpart; the cross-family comparison goes to
  Limitations.
- E007 (experiments/E007-confirm) is E006's main tier: test seeds 3000-3299 for Qwen3.5-0.8B (float32) and 4B
  (float16, 9.3 GB; float32 does not fit a T4), gates G7 (twin-first effect, fresh dev scenes), G8 (rewind with an
  unrelated earlier image, with the collateral test G6 required) and G9 (4B float16 feasibility).

## 2026-12-21 D16. Paper story after E007: "the memory that leaks also separates"; E009 pre-registered
- E007 on test seeds: 0.8B passes M1-M7 and fails M8; 4B passes only M4 (before-image effects reverse sign; strict
  accuracy 100% in every non-twin condition).
- The user approved the story: (1) 0.8B harm from an irrelevant earlier image, (2) route through the DeltaNet state,
  (3) at 4B margins move, no decision changes, (4) the same state keeps look-alike images apart (exploratory).
- Not claimed: "amplifying at 4B" (ceiling); "twin first corrupts binding" at 0.8B (it answers from the first image in
  both orders); "rewind is a fix" (M8 failed).
- paper_v3 drafted around it (title, abstract, intro, results, conclusion, limitations; tables generated by
  paper_v3/make_tables.py). The method subsection on cache swap and object-cell probe is switched off until E008.
- E009 (experiments/E009-separates) pre-registers N1-N5 on unused test seeds 3300-3599; not launched. E008 (dev-only
  findings) is not yet written; its script changes in code/qwen/g1*.py and g3.py are uncommitted and unverified.

## 2026-12-22 D17. One rule for consistency checks (identities), applied to every experiment
- Same-route identities (the two sides run the same kernels: no-op state mix, own-state mix, no-op mask, delimiter
  scaling with lambda 1) must agree to 1e-4 in float32 and 1e-3 in float16. Different-route identities (the two sides
  run different kernels or chunkings: one chunk vs two chunks, chunked vs the plain forward, all routes closed vs the
  position shift) must agree to 1e-3 in float32 and 0.10 in float16.
- The split identity (one chunk vs two chunks of the same tokens) was listed as same-route in E012, E013 and E014. It is
  different-route. The human approved the reclassification for E012 (2026-12-22) and asked that it be applied
  consistently across all experiments if harmless. It is harmless: in float32 every split identity is <= 6.1e-5 (inside
  both limits); in float16 the 4B values (0.039 E012, 0.047 E014) match earlier different-route float16 values (0.031,
  0.055); the intervention identities are exactly 0; no rule outcome is near enough to the margin to change.
- Applied in scripts/e012_rules.py, e013_gate.py, e014_rules.py. g10.py, g11.py and g15.py compute float32 validity
  only (Mac runs) and pass under either classification; a float16 run of g15.py (E015 at 4B) must use this rule.
- The paper states the rule once in its consistency-check table.

## 2026-12-23 D18. Follow-ups for the order-word result: E022 (wordings), E023 (state direction), E024 (documents)
- paper_v3 session. Three gaps a reviewer would raise, each pre-registered before any run of its script: the effect could
  be a quirk of "first" and "last" (E022), "the state marks order" says nothing about what the mark is (E023), and the
  passages are templated captions (E024, SQuAD paragraph pairs, CC BY-SA 4.0).
- Gates G22, G23, G24 pending. Twin test seeds: 4900-5199 (E022), 5200-5499 (E023). NaturalBench order[1200:1450] is shared
  by E022 and E023 and is the last unused range.
- These add evidence to whichever empirical paper is submitted (paper_v3 or paper_merged, user to choose).

## 2026-12-24 D19. Remaining runs use the new Kaggle token
- User's direction: the old account has no compute left, use the token now in .env and upload the data there.
- The four private datasets (NaturalBench subsets, SQuAD pairs) are re-uploaded with the same files and licence notices.
  Nothing else changes: same scripts, rules and seeds, transformers 5.27.1, T4. The copies on the old account are still
  to be deleted.
- kaggle_run.py now reads the account name from the token (`kaggle config view`), not from the notebook list.
- First launches on the new account (E024 gate, E021 nb4b, 24 Dec) stopped at pip install: no internet. A diagnostic
  notebook showed no GPU either, though the datasets mount. No experiment code ran, so G24 stays pending and nothing is
  a result. Cause to fix: phone verification of the account. Then rerun both.

## 2026-12-23 D20. Two submissions: one empirical paper and one theory paper (logged 24 Dec)
- The user asked to merge the empirical drafts (paper/, overleaf_newwriteup/, paper_v3/) into paper_merged/ and to keep the
  theory paper (paper_v4_math/) separate. paper_v3 continues as the focused alternative. paper_merged widens the one-family
  scope of D11 and D15.
- Only one of paper_v3 and paper_merged can be submitted, since they report the same results. NOT YET CHOSEN.
- Claim split between the empirical and theory papers: paper_v4_math/CLAIMS.md, applied to the theory paper on 23 Dec.
- Target: the ACL main track through ARR January 2027, deadline 4 Jan 2027 AoE (user, 23 Dec).

## 2026-12-23 D21. Theory paper after the R and S test batteries (logged 24 Dec)
Details and tables: paper_v4_math/experiments/README.md. Consequences were fixed before each run.
- R: the claim "order needs both recurrent links" is WITHDRAWN (rules R1 and R4.1 failed).
- S: the second image's attention key-value entries carry the first-image contrast at 0.8B, 2B, 4B and on photos, but only
  38 to 80% of the order-word sensitivity.
- Repair: no layer reset tested is one. A fitted head-level edit is one at 0.8B in wording W1, replicated on 200 new scenes.
  It failed in wording W3 and was tested at 0.8B only.
- U (the repair at 2B) is registered and not run. Scenes 4600-4799 are reserved for it. The paper does not mention it
  until it has run.

## 2026-12-23 D22. Prior work found after the drafts were written (logged 24 Dec)
- Rao and Callison-Burch (arXiv 2612.17970) show order invariance by isolating the recurrent state, for text options on
  Qwen3.5. Order invariance is therefore not a headline claim. paper_merged and paper_v4_math cite it. paper_v3 does not yet.
- Proposed, not decided: an outside two-image test in the style of SceneOne (arXiv 2612.01895), rebuilt on cleared photos.
- Details: paper_v4_math/related_work_search/deep_scan.md.

## 2026-12-24 D23. Data use
- Rule (user, 23 Dec): datasets must be usable at large technology companies, at least for research.
- ColorSwap is NOT APPROVED for use (user, 24 Dec). No new ColorSwap runs. E013, E014, the ColorSwap part of E019 and
  every draft that reports them have to drop it before any submission. The stored results stay as a record.
- NaturalBench: the licence review cleared only the DOCCI photos. The Flickr30K half is non-commercial. Using DOCCI items
  only is a recommendation that no draft applies yet.
- SugarCrepe (COCO photos): not cleared by the review.
- NaturalBench, SQuAD and SugarCrepe still have to be checked against the approved list.
- Review notes: paper_v4_math/related_work_search/dataset_licences.md. It is not legal advice.

## 2026-12-24 D24. E021 outcome: write "inherited state", not "recurrent state"
- For twin images and long passages at 4B the carrier is "mixed" (delta-rule matrices and convolution buffer). By the
  consequence fixed in the E021 registration, no draft says "recurrent state" alone for images.
- E021 NaturalBench jobs have not run.

## 2026-12-24 D25. Theory direction
- User: analyse the finished runs first, then run experiments to find the theory, then do the mathematics. Prefer general
  methods for explaining existing models over hand-built probes, and ask whether binding loss holds for every embedding
  dimension.
- Cite before claiming anything about dimension: Kin Ian Lo, The Limits of Binding in Dual Encoders (arXiv 2608.15971).
- Proposed, not yet accepted: decompose the k! x k! score matrix by the irreducible representations of S_k.

## 2026-12-24 D26. Environment locked for new GPU hardware
- Future runs will use a new GPU (user). Added pyproject.toml, uv.lock, .python-version and project.yaml.
- torch 2.11.0+cu130 and transformers 5.27.1 are what the recorded T4 runs used. Other package versions were not recorded
  by those runs.
- Before numbers from a new GPU are used, rerun the E007 gate there and compare with the stored T4 summary (project.yaml).

## 2026-12-24 D27. Two papers, one folder each; older drafts archived
- User: skip Kaggle, the remaining runs go to a new GPU machine. The goal is two papers: (1) an empirical one that finds
  where the Gated DeltaNet layers lose attribute binding and gives a new fix, (2) a mathematical one that proves something
  about the attribute binding problem, ideally a closed form. Archive what is old but important, remove the rest.
- (1) is paper_empirical/ (was paper_v3/) and (2) is paper_math/ (was paper_v4_math/). This settles D20: of the two empirical
  drafts, paper_v3 is the one about DeltaNet layers only. That is Claude's reading of the user's description.
- Archived: paper/, overleaf_newwriteup/, paper_merged/, and the CLIP code and results that only they use (archive/README.md).
- Removed, all tracked ones still in commit d0a1012: the math paper's first draft, its 23 Dec backup and its copy from
  before the restyle, 193 source copies in its run outputs, PNG previews of draft 1, code/runq.sh, LaTeX build files.
- Records written before today keep the old folder names. No registered text or script was edited.
- Open, for the user. Neither draft matches its aim yet:
  - (1) leads with the words "first" and "last". Binding lost through the state is one subsection: at 0.8B an unrelated
    earlier image takes strict accuracy from 94% to 73%. At 2B the contrast drops too. At 4B no decision changes.
  - The only fix with positive evidence is the head-level edit (S battery). It was fitted and tested at 0.8B only, passed
    its test in one of two wordings, and lowered yes/no accuracy for telling images apart from 0.79 to 0.68. CLAIMS.md gives
    it to (2), so it has to move to (1) or (1) needs its own fix.
  - (2) proves results about image order. A closed form for attribute binding would be new work. D25 has one idea.

## 2026-12-24 D28. The repair moves to the empirical paper
- Closes the open point of D27 about the fix. The user left the choice to Claude ("Do whatever makes the most sense").
- paper_empirical/ now reports the head-level edit as the **fitted partial reset** (Sections 4.2 and 5.8, Appendix C), with T2, R5.2,
  R5.3, P1 to P4, L4 and L5, failures included. Every number comes from `make_partial.py`. The word "repair" is not used
  for it there, because E020 uses it for one generic state after independent prefill.
- paper_math/ keeps Theorem 4 (when an edit can exist) and its first-order check on the network (R5.1).
- Corrected on the way: the 200 test scenes were called "fresh". The edit had not seen them, but E012 had scored the usual and
  reset states on them. The math paper's GPU time was 3.8 h, from before the S battery, and is now about 7.5 h.
- Added after a check against the raw scores: the fitted partial reset gains 5 points of yes/no accuracy after an unrelated scene
  and loses 11 about the first image, so over the two questions it loses more than it gains. The text now says so. A better
  fix has to protect yes/no accuracy as well.
- Still open: the math paper is about image order, and a closed form about attribute binding would be new work (D25, notes/).

## 2026-12-26 D29. One problem statement, two registered tests; other new runs paused
- User: the experiments looked random and progress slow. Then "take the best decision here". The choice below is Claude's.
- Problem statement in notes/2026-12-26-problem-statement.md. Each new run has to answer one of its questions.
- Registered, not run: E025 (is the state's effect on the second picture one shared vector) and E026 (does the model answer
  from the wrong photo in normal reading of 5 photos). E025 decides whether there is a method, E026 whether there is a
  problem that needs one.
- Paused until E025 and E026 are read: E022 to E024, E030 to E040 and E041 to E046. Their registrations and notes stay.
  Kept: the E007 check on the new GPU, and E018.
- E026 runs Qwen3-VL 2B and 4B as the one attention-only control (approved by the user on 25 Dec, replaces D15 for this).
- E026 uses only the DOCCI groups of NaturalBench (user, 25 Dec: DOCCI can be used).
- For the agent on the GPU server, which does not see the chat: serverchecklist.md holds the plan, the evidence, the
  decision table and the run steps.
