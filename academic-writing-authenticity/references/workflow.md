# Workflow Reference

## 1. Build a profile from prior papers

```bash
python scripts/build_profile.py \
  --input-dir prior_papers/ \
  --output-dir profile_run/ \
  --author-id author_001 \
  --preset general \
  --min-group-n 3
```

`prior_papers/` may contain `.md` or `.txt` files. Markdown headings are used for
section detection. For clinical papers, use `--preset medical`.

The script runs three steps:

1. `parse` — split each paper into sections and write `profile_run/corpus/manifest.csv`.
2. `extract` — compute the 55-feature table at `profile_run/features.csv`.
3. `stylometry` — build `profile_run/profile/stylometry_profile.json` with
   section scopes, bootstrap intervals, quantile grids, and reference distances.

Check `profile_run/profile/stylometry_metadata.json` and the report. If a section
has fewer than `--min-group-n` documents, the profile uses a pooled scale for
that section; this is recorded per comparison as `scale_source`.

**How much data?** Aim for at least five prior papers and at least three
samples per section. More is better; a profile is not a validated biometric
model.

## 2. Review the target paper

```bash
python scripts/review_paper.py \
  --paper manuscript.md \
  --profile profile_run/profile/stylometry_profile.json \
  --output-dir review/ \
  --preset general \
  --min-words 10 \
  --max-suggestions 2
```

If the profile is built in the same run:

```bash
python scripts/review_paper.py \
  --paper manuscript.md \
  --features profile_run/features.csv \
  --author-id author_001 \
  --output-dir review/
```

Without a profile, the review still produces within-paper consistency and
repetition diagnostics; profile-distance columns are blank.

### What to read first

1. `review_metadata.json` — counts and warnings.
2. `paragraph_review.csv` — sort by `profile_distance` (descending) and inspect
   `reliability`.
3. `suggestions.csv` — high priority first; each row has `observation`,
   `suggestion`, and `evidence`.
4. `repeated_phrases.csv` — check whether repetition is intentional terminology.
5. `review_report.html` — share this with the user if they want a readable view.

Paragraph IDs have the form `S02P003`: section 2, paragraph 3. Use them in every
finding so the user can locate the text.

## 3. Present findings

Use this structure per finding:

- **Location:** `S02P003`, Introduction, paragraph 3 (52 words; moderate
  reliability).
- **Observation:** sentence length is 116 words versus the author's section
  median of 16.5 (robust z = +62, approximate percentile 100).
- **Interpretation:** the paragraph contains one very long sentence; this may
  reduce clarity, but the deviation itself is not evidence of AI use.
- **Suggestion:** consider splitting the sentence at “and this gap matters...”;
  preserve the claim and citations.
- **Fact check:** paragraph contains no numbers or citations (or: contains [1]
  and 45%; verify before and after).

Do not dump the entire CSV. Lead with a small number of actionable findings.

## 4. Apply and verify an edit

The user or the agent edits one paragraph. Save the original and revised
paragraph text to separate files, then:

```bash
python scripts/record_revision.py \
  --log review/revision_log.jsonl \
  --suggestion-id SUG-0004 \
  --paragraph-id S02P001 \
  --original /tmp/original_paragraph.txt \
  --revised /tmp/revised_paragraph.txt \
  --note "Split one sentence; no claim changed"
```

For a whole-document check:

```bash
python scripts/verify_revision.py \
  --original manuscript.md \
  --revised manuscript_revised.md \
  --output-dir fact_check/
```

Exit codes:

- `0` — no critical number/citation change.
- `2` — critical change; resolve before accepting.
- `1` — input or runtime error.

Inspect `fact_check/fact_check.md`. Warnings for abbreviations, hedges, or
negation require human review but do not block automatically.

## 5. Iterate

Re-run `review_paper.py` after a revision round. Keep the previous review output
and revision log; do not overwrite them if you need an audit trail. Compare the
new paragraph metrics with the old ones, but remember that shortening a
paragraph changes length-sensitive features and reliability.

## Troubleshooting

| Symptom | Likely cause | Action |
| --- | --- | --- |
| `No module named spacy` | Dependencies missing | `pip install -r requirements.txt` |
| Dependency features blank | spaCy model missing | `python -m spacy download en_core_web_sm` |
| `Profile author ... does not match` | Wrong `--author-id` | Use the profile's author or rebuild |
| Many low-reliability paragraphs | Very short paragraphs | Treat metrics as weak; use within-paper checks |
| `critical=yes` after an innocuous edit | Number/citation regex caught a change | Inspect `fact_check.md`; confirm or revert |
| Paragraph alignment = no | Paragraph count changed | Review the document-level diff and paragraph mapping manually |
| Huge robust z for a near-zero baseline | Degenerate scale | Check `scale_source`; floor-scale rows are excluded in review |

## Reproducibility

The review writes `review_metadata.json` with the paper path, profile author,
preset, thresholds, counts, and output names. The profile contains its schema
version and feature definitions. Keep both with any reported results.
