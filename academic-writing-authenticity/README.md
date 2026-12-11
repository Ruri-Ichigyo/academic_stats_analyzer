# Academic Writing Authenticity Skill

A self-contained Agent Skill for paragraph-level, profile-aware review of
English academic papers. It reports descriptive style deviations, proposes
explainable clarity/consistency edits, keeps a revision log, and checks that
numbers and citations survive revisions.

**It is not an AI detector, an authorship attribution tool, or a humanizer.**
See `references/guardrails.md`.

## Package layout

```
academic-writing-authenticity/
├── SKILL.md                 # Agent Skill entry point
├── README.md
├── requirements.txt
├── scripts/
│   ├── build_profile.py     # parse + extract + stylometry
│   ├── review_paper.py      # paragraph review
│   ├── verify_revision.py   # fact-preservation diff
│   └── record_revision.py   # append to revision log
├── lib/academic_stats/      # vendored analyzer (no install needed)
├── references/
│   ├── workflow.md
│   ├── guardrails.md
│   ├── suggestion-policy.md
│   └── fact-preservation.md
└── examples/
    ├── paper.md
    └── profile.json
```

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Python 3.11+ is required. The vendor directory means `academic-stats` does not
need to be installed; the scripts add `lib/` to `sys.path`.

## Quick start

```bash
python scripts/review_paper.py \
  --paper examples/paper.md \
  --profile examples/profile.json \
  --output-dir /tmp/academic-review-demo
open /tmp/academic-review-demo/review_report.html
```

Build a profile from your own prior papers:

```bash
python scripts/build_profile.py \
  --input-dir prior_papers/ \
  --output-dir profile_run/ \
  --author-id author_001
```

Review with it:

```bash
python scripts/review_paper.py \
  --paper manuscript.md \
  --profile profile_run/profile/stylometry_profile.json \
  --output-dir review/
```

Verify a revision:

```bash
python scripts/verify_revision.py \
  --original manuscript.md \
  --revised manuscript_revised.md \
  --output-dir fact_check/
```

## What gets measured

- 55 lexical, sentence, syntactic, punctuation, readability, and lexical-diversity
  features.
- Section-aware author baselines with robust median/MAD scales, bootstrap
  confidence intervals, and quantile grids.
- Per-paragraph robust z, approximate percentile, style distance, reliability,
  and natural-language explanations.
- Within-paper section consistency and repeated content n-grams.
- Fact-token diffs for numbers, citations, abbreviations, hedges, and negation.

Mechanical length features are excluded from the style distance; they are still
available in the feature table and are reported separately as
`profile_distance_all`.

## Honest limitations

- A profile describes observed writing, not a true style distribution.
- Paragraph-level statistics are noisy, especially under 100 words.
- Section scopes with few documents use pooled scales.
- Percentiles are approximate and z-scores are descriptive, not tests.
- The fact checker is regex-based and cannot verify meaning, tables, figures, or
  equations.
- No result identifies who or what wrote a text.

## Example data

`examples/profile.json` was built from the synthetic/demo papers in the analyzer
repository. It is an illustration of the file format and workflow, not a profile
of a real person. Replace it with a profile built from the actual author's prior
work before drawing any substantive conclusion.

## Version

Skill package v0.6.0, aligned with the analyzer v0.6.0 Phase 4 implementation.
