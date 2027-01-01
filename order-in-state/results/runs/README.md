Raw scores and verdicts of earlier runs, used by `paper/make_runs.py` and `paper/make_clevr.py`.

- `E024`: pairs of SQuAD paragraphs. `E073`: pairs of CLEVR images. The job label `nb` and the field `donor` in these files are fixed strings of the loader, not the data. Donors and items come from one folder, and the scores of the usual pass equal those of `e016`, whose file stores CLEVR as the source of every item.
- `E012`, `E025`, `TT1`, `E060` to `E064`, `E070`: verdicts on our own drawn scenes and template passages.
