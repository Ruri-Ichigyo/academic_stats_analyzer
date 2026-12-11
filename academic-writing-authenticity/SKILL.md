---
name: academic-writing-authenticity
description: Review an English academic paper paragraph by paragraph for statistical style consistency against the author's own section-aware profile, with explainable revision suggestions, a revision log, and scientific-fact preservation checks. Use when asked to check an academic manuscript's writing consistency, compare a paper with the author's prior papers, locate paragraphs that deviate from the author's style, propose clarity or consistency edits, or verify that numbers and citations survived editing. Descriptive only: not an AI detector, not an authorship decision, and not a humanizer.
---

# Academic Writing Authenticity

A paragraph-level review workflow for English academic papers. It combines the
statistical analyzer, the personal stylometry engine, and a conservative
revision protocol.

**Core rule: describe, explain, and verify. Never judge AI origin or authorship,
never rewrite a paper automatically, and never alter a scientific claim to make
a metric look better.**

## What this skill does

1. Segments a paper into section-aware paragraphs.
2. Compares each paragraph with the author's own section-stratified profile
   (robust z, approximate percentile, distance, reliability flag).
3. Adds within-paper consistency and repeated-phrase checks.
4. Produces explainable suggestions tied to feature deviations.
5. Records proposals and applied edits in a JSONL revision log.
6. Verifies that numbers, citations, abbreviations, hedges, and negation were
   preserved after an edit.

## What it must not do

- Do not answer “is this paper AI-generated?” with this tool. It has no
  AI-origin classifier and its features are not evidence of authorship.
- Do not “humanize” text, evade detectors, or optimize a score.
- Do not silently edit the manuscript. Present suggestions; apply only edits the
  user approves.
- Do not change numbers, citations, hedges, or claims to reduce a deviation.
- Do not describe a statistical deviation as deception, misconduct, or proof of
  AI use.

Read `references/guardrails.md` before giving a verdict-like answer.

## Prerequisites

- Python 3.11+ with `numpy`, `pandas`, `scipy`, `spacy`, `matplotlib`.
- spaCy English model: `python -m spacy download en_core_web_sm`.
- No package installation is required: `lib/` contains the vendored library.

## Quick start

From this skill directory:

```bash
# 1. Build an author profile from prior papers (optional if one is supplied)
python scripts/build_profile.py \
  --input-dir /path/to/prior_papers \
  --output-dir /path/to/profile_run \
  --author-id author_001 \
  --preset general

# 2. Review the target paper
python scripts/review_paper.py \
  --paper /path/to/manuscript.md \
  --profile /path/to/profile_run/profile/stylometry_profile.json \
  --output-dir /path/to/review \
  --preset general

# 3. Verify a revised draft
python scripts/verify_revision.py \
  --original /path/to/manuscript.md \
  --revised /path/to/manuscript_revised.md \
  --output-dir /path/to/fact_check

# 4. Record one applied edit
python scripts/record_revision.py \
  --log /path/to/review/revision_log.jsonl \
  --suggestion-id SUG-0001 \
  --paragraph-id S02P001 \
  --original /path/to/original_paragraph.txt \
  --revised /path/to/revised_paragraph.txt \
  --note "Split one long sentence; meaning unchanged"
```

Try the bundled example:

```bash
python scripts/review_paper.py \
  --paper examples/paper.md \
  --profile examples/profile.json \
  --output-dir /tmp/academic-review-demo
```

## Review workflow

1. **Establish the reference.** Use the author's own prior papers. If no profile
   exists, build one with `build_profile.py`. Explain that sections with few
   samples use pooled scales, and that a profile describes observed writing, not
   a true style distribution.
2. **Run the review.** Read `review_metadata.json` first, then
   `paragraph_review.csv` and `suggestions.csv`. Treat paragraphs under 100
   words as low/moderate reliability.
3. **Explain, do not accuse.** For each finding, quote the paragraph ID, the
   feature name, the observed value, the author baseline, the robust z, and the
   approximate percentile. Use `observation` and `evidence` from the CSV.
4. **Prioritize.** Lead with high-priority, non-mechanical deviations that have
   a plausible clarity or consistency interpretation. Ignore suggestions that
   do not fit the scientific context.
5. **Propose paragraph-level edits.** Keep the claim fixed. Never introduce a
   new number, citation, abbreviation, or hedge. Show the user the before/after.
6. **Verify facts.** After any accepted edit, run `verify_revision.py` or
   `record_revision.py`. A critical result means a number or citation changed;
   resolve it before accepting the revision.
7. **Record.** Append applied edits to `revision_log.jsonl` with the suggestion
   ID and paragraph ID. Keep the machine-readable log with the manuscript.

## Output files

| File | Meaning |
| --- | --- |
| `review_report.html` / `.md` | Human-readable report with diagnostics, suggestions, repetition, and protocol |
| `paragraph_review.csv` | Per-paragraph metrics, reliability, distance, top feature |
| `paragraph_feature_details.csv` | Long-form feature evidence (observed, baseline, z, percentile, explanation) |
| `paper_consistency.csv` | Per-paragraph robust z against the paper's own section median |
| `repeated_phrases.csv` | Repeated content n-grams and the paragraphs where they occur |
| `suggestions.csv` | Explainable, evidence-linked suggestions |
| `revision_log.jsonl` | Proposed and applied revisions with hashes and fact checks |
| `review_metadata.json` | Counts, profile identity, warnings, outputs |
| `fact_check.md` / `.json` | Fact-preservation diff for a revision |

## Interpreting evidence

- `robust_z` is `(observed - median) / robust scale`. It is descriptive, not a
  significance test.
- `profile_distance` is the median absolute z over style features. Mechanical
  length features are excluded; `profile_distance_all` is reported separately.
- `approx_percentile` comes from the profile's quantile grid; it is coarse.
- `reliability` reflects paragraph length: `<50` words is low, `<100` moderate.
- `paper_consistency_*` compares a paragraph with its own section, which is a
  different and often more useful reference than the author's global profile.
- A deviation can be intentional: a limitations paragraph may be more hedged, a
  methods paragraph more repetitive. Context wins over the metric.

## Suggestion policy

Suggestions are rule-based, direction-aware, and capped per paragraph. They are
never generated for mechanical length features, and they never recommend
detector evasion. See `references/suggestion-policy.md` for the exact thresholds
and phrasing rules.

Fact-sensitive paragraphs (containing numbers or citations) are flagged. Any
edit there requires explicit fact verification and user approval.

## Fact preservation

`verify_revision.py` compares:

- numbers (including percentages and units),
- bracketed and author-year citations,
- all-caps abbreviations,
- hedges (`may`, `might`, `suggest`, `approximately`, ...),
- negation (`not`, `no`, `never`, ...).

A change to a number or citation is **critical** and exits with code `2`. A
change to an abbreviation, hedge, or negation is a **warning**. See
`references/fact-preservation.md` for regex scope and limitations. The checker
does not understand tables, figures, equations, or meaning; it is a safety net,
not a proof of semantic equivalence.

## References

- `references/workflow.md` — commands, inputs, outputs, and a step-by-step run.
- `references/guardrails.md` — prohibited claims and safe wording.
- `references/suggestion-policy.md` — thresholds, feature rules, and limits.
- `references/fact-preservation.md` — what is checked and what is not.

## Failure modes to report honestly

- No profile and no prior papers: only within-paper consistency and repetition
  checks are available.
- Very short paragraphs: statistics are unstable; say so.
- Missing spaCy model: dependency features are unavailable.
- Profile sections with few documents: pooled scales are used; do not over-read
  small differences.
- A revision changes paragraph count: paragraph alignment falls back to a
  document-level fact diff.
