# Submission checklist: ARR January 2027 (ACL 2027)

Checked on 23 Dec 2026 against the [ACL 2027 CFP](https://www.aclweb.org/portal/content/acl-2027-first-call-papers),
the [ARR CFP](https://aclrollingreview.org/cfp), [ARR qualifications](https://aclrollingreview.org/qualifications) and the
[OpenReview profile FAQ](https://docs.openreview.net/getting-started/frequently-asked-questions/why-does-it-take-two-weeks-to-moderate-my-profile).
Re-read them before submitting.

## Dates

| When (AoE) | What | Who |
|---|---|---|
| **28 Dec 2026** | Last day to apply for manual verification as a qualified service contributor | authors |
| Before 4 Jan | Submitting author has an OpenReview account. A new profile with a personal (non-institutional) email is moderated, which can take two weeks: do it now | every author |
| **4 Jan 2027** | Submission deadline. The author list is final | authors |
| +48 hours | The service contributor registers | contributor |
| +1 week | Every author's OpenReview profile is complete, with ORCID | every author |

**Service contributor.** Each submission needs a qualified contributor: a PhD holder or faculty member with at least 2
major CL papers, or a doctoral student (or industry researcher with a Masters) with at least 3. Others can apply for manual
verification (for example with 10 or more reviews). The contributor need not be an author. Without one, the paper goes into
a lottery and may be desk rejected.

Qualification is tied to the submission's track (checked 24 Dec). ICLR, ICML and NeurIPS papers are listed only for the
Machine learning track, not for Interpretability or Multimodality, so they should not be counted for this paper. The
contributor must know the submission and confirm that it is of the expected quality.

## In the paper

- [ ] At most 8 content pages (now about 7.8 with the partial reset, before E018 and E020).
- [x] A section titled "Limitations" before the references. Required, or desk rejected.
- [x] Official ACL review style, anonymous.
- [x] No author, timestamps or paths in the PDF.
- [ ] No red TODOs left.
- [ ] No ColorSwap results (not approved for use, DECISIONS D23).
- [ ] Every dataset used is on the approved list and its licence allows the use (D23).
- [ ] Every citation checked (done 23 Dec for the current list, recheck any added later).

## In the submission form

- [ ] Responsible NLP checklist. Wrong answers can get the paper desk rejected.
- [ ] Disclose generative AI use for writing and coding in that checklist. Draft text, to be checked by the authors and used
  only if true: "An AI assistant (Claude, through Claude Code) was used to write experiment and analysis code, to draft and
  edit text and to check references. The authors reviewed the code, results and claims and are responsible for them."
- [ ] Declare the preprint status.
- [ ] Code and data as anonymised supplementary material (no Dropbox or personal links). Remove the Kaggle user name from the
  configs.
- [ ] Concurrent submissions by the same authors: no overlap in stated contributions, each cites the other as
  "Anonymous (2026). Title. Under review." and uploads an anonymised copy. This covers the math paper (paper_math).
- [x] Only one empirical paper is submitted. paper_merged, which reported the same results, is archived (DECISIONS D27).
