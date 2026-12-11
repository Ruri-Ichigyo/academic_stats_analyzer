# Changelog

## v0.6.0 — Phase 4 paragraph review and Agent Skill

- Added `review.py`: section-aware paragraph segmentation (`S02P003` IDs),
  profile-aware diagnostics, reliability flags, within-paper consistency,
  repeated-phrase detection, and direction-aware explainable suggestions.
- Added scientific-fact preservation: regex extraction and diff for numbers,
  citations, abbreviations, hedges, and negation; critical/warning levels;
  paragraph-level reporting when paragraph counts align.
- Added JSONL revision logs with proposed/applied status, before/after hashes,
  word counts, notes, and fact-check results.
- Added `review`, `verify-revision`, and `review-record` CLI commands.
- Added Markdown and self-contained HTML review reports.
- Added the self-contained Academic Writing Authenticity Skill with vendored
  library, workflow/guardrail/suggestion/fact references, and example data.
- Added 6 review tests (total 79); no detector-evasion, authorship, or automatic
  rewriting behavior.

## v0.5.0 — Phase 3 benchmark adapters and validation

- Added schema-tolerant benchmark adapters for generic, RAID, MGT-Academic,
  MedAID-ML, and MICCAI/biomedical CSV/JSONL/JSON/Parquet inputs, with explicit
  column and label maps.
- Added a canonical benchmark manifest, text normalisation, group-aware splits,
  and a synthetic smoke fixture.
- Added leakage-aware grouped cross-validation with L2 logistic regression and
  an interpretable univariate baseline (no scikit-learn dependency).
- Added five experiment families: univariate separability, grouped
  classification, length bands, domain/section transfer, and attack slices.
- Added feature-group ablations and optional PPL merging.
- Added Markdown and self-contained HTML benchmark reports.
- Added 7 benchmark tests (total 73).

## v0.4.0 — Phase 2 (Personal Stylometry Engine)

- Added versioned, exportable stylometric profiles with section scopes,
  bootstrap CIs, quantile grids, and feature definitions.
- Added target-text and target-manifest checks with robust z, approximate
  percentile, direction, and per-feature natural-language explanations.
- Added leave-one-document-out internal consistency, empirical distance
  percentiles, document medians, and a pairwise consistency matrix.
- Style distance excludes mechanical length features; `profile_distance_all`
  is reported separately for transparency.
- Added `academic-stats stylometry`, Markdown/HTML reports, and 5 tests
  (total 66).

## v0.3.0 — Phase 1 completion

- Added optional fixed-causal-LM PPL analyzer (`ppl`) with token-level scoring,
  sliding windows, document/section aggregates, and pinned model metadata.
- Added `--preset medical` clinical section aliases (Patients and Methods,
  Statistical Analysis, Strengths and Limitations, ...).
- Added self-contained HTML visual report (`visual`) with embedded figures,
  section heatmaps, length sensitivity, redundancy, ICC, PPL, and shortlist.
- Added one-command `pipeline` (parse → extract → E1–E6 → optional PPL → HTML).
- Added synthetic medical example corpus.
- Added 7 tests (PPL, visual report, medical preset); total 61.

## v0.2.0 — Research platform

- Replaced the v0.1 ad-hoc extractor with a documented 55-feature registry.
- Added TXT/Markdown corpus parsing and manifest generation.
- Added E1–E6 experiments, BH-FDR, bootstrap intervals, effect sizes,
  redundancy clusters, length stratification, and HTML/Markdown reports.
- Added section-stratified author profiles, leave-one-document-out deviations,
  stability diagnostics, and a heuristic feature shortlist.
- Removed the `textstat` dependency; readability is now offline and deterministic.
- Added 54 tests and a clean package entry point.

## v0.1.0 — Initial scaffold

- Feature extraction, batch extraction, author profile, section report, and two
  basic unit tests from the original research specification.
