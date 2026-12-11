# Roadmap

This file maps the four-phase research plan to the current codebase. Status is
about engineering readiness, not empirical validation.

## Phase 1 — Statistical linguistics foundation

**Status: implemented in v0.3.**

| Requirement | Implementation |
| --- | --- |
| Lexical, syntactic, entropy features | 55-feature registry in `definitions.py` / `features.py` |
| PPL | optional `ppl` command with a fixed causal LM, window/stride, document and section aggregates |
| English medical paper analyzer | `--preset medical` clinical heading aliases + `examples/medical_corpus/` |
| Visual statistical report | self-contained `visual_report.html` with embedded figures |
| One-command operation | `academic-stats pipeline` |

**Deliverable: Statistical Analyzer** — `academic_stats_analyzer_v0_3.zip`.

## Phase 2 — Personal writing profile

**Status: implemented in v0.4.**

Implemented:

- section-stratified author profiles (`profile --group-by section`),
- bootstrap confidence intervals for medians,
- leave-one-document-out stability and self-inclusion diagnostics,
- portable `stylometry_profile.json` with scopes, quantile grids, and feature definitions,
- target-text and target-manifest checks with robust z, approximate percentile,
  direction, and natural-language explanations,
- leave-one-document-out document distances, empirical distance percentiles,
  document medians, and a pairwise consistency matrix,
- Markdown and self-contained HTML reports.

**Deliverable: Personal Stylometry Engine** — available as `academic-stats stylometry`.

## Phase 3 — Benchmark and algorithm validation

**Status: adapters and evaluation implemented in v0.5; real benchmark numbers require licensed local data.**

Implemented:

- schema-tolerant adapters for RAID, MGT-Academic, MedAID-ML, and
  MICCAI/biomedical CSV/JSONL/JSON/Parquet inputs, with column/label maps,
- canonical benchmark manifests, text normalisation, and group-aware splits,
- a deterministic synthetic fixture for pipeline smoke tests,
- leakage-aware document-grouped cross-validation with logistic regression and
  an interpretable univariate baseline,
- five experiment families: univariate separability, grouped classification,
  length bands, domain/section transfer, and attack slices,
- feature-group ablations and optional PPL merging.

Remaining: run the adapters on the actual licensed benchmark copies, document
the exact revisions/splits, and report the resulting tables. No benchmark data
is bundled.

**Deliverable: Benchmark & Experimental Results.**

## Phase 4 — Agent Skill

**Status: implemented in v0.6; depends on Phase 2/3 validation for substantive
claims.**

Implemented:

- paragraph segmentation and location-aware IDs (`S02P003`),
- profile-aware diagnostics with reliability flags and feature explanations,
- within-paper consistency and repeated-phrase checks,
- direction-aware, capped, explainable revision suggestions,
- Markdown and self-contained HTML review reports,
- JSONL revision logs with proposed/applied status and paragraph hashes,
- scientific-fact preservation checks for numbers, citations, abbreviations,
  hedges, and negation, with critical/warning levels,
- the self-contained `academic-writing-authenticity` skill package with
  vendored library, scripts, references, and examples,
- explicit guardrails against AI-detector, authorship, and humanization claims.

**Deliverable: Academic Writing Authenticity Skill** — published in
[`lanshi17/my-skills`](https://github.com/lanshi17/my-skills/tree/main/academic-writing-authenticity)
and distributed as a separate zip.

Remaining for research use: validate the suggestion rules and reliability
thresholds with domain experts, and test the fact checker on real revision
histories. The checker is a regex safety net, not a semantic proof.
