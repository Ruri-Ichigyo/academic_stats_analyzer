# Academic Statistical Analyzer v0.6

A reproducible research scaffold for **descriptive statistical linguistics** of academic English writing. It extracts interpretable lexical, probabilistic, sentence, syntactic, punctuation, and readability measurements, then runs a designed set of reproducibility and distribution experiments.

The core analyzer is descriptive: it does **not** produce an AI-origin probability and does **not** rewrite text to change a detector score. The Phase 3 benchmark module trains classifiers only to validate whether statistical features carry signal under a research protocol; it is not a detector product. PPL is an optional, model-relative analyzer.

## What's new (v0.1 → v0.6)

| Area | v0.1 | v0.6 |
| --- | --- | --- |
| Features | ~45 ad-hoc names, partial documentation | **55 features** in a declarative registry with formulas, units, prerequisites, and notes |
| Readability | optional `textstat` dependency | built-in deterministic syllable counter and formulas (offline, no NLTK download) |
| Experiments | separate profile / section scripts | **E1–E6 runner** with a Markdown report, CSVs, metadata, and optional plots |
| PPL | deferred | optional fixed causal-LM PPL with window/stride, token sums, document and section aggregates |
| Medical | generic headings | `--preset medical` clinical section aliases and a one-command medical pipeline |
| Reporting | Markdown + separate plots | self-contained **HTML visual report** with embedded figures |
| Statistics | medians + raw p-values | bootstrap CIs, rank effect sizes, **BH-FDR correction**, length stratification, redundancy clustering |
| Profiles | pooled only | section-stratified profiles, leave-one-document-out stability, self-inclusion diagnostics |
| Personal stylometry | descriptive profile only | **portable profile JSON, target-text checks, feature explanations, consistency matrix** |
| Benchmark validation | none | **dataset adapters, grouped cross-validation, five experiments, ablations** |
| Paragraph review | none | **section-aware paragraph diagnostics, explainable suggestions, revision log, fact-preservation checks** |
| Deviations | profile includes the scored sample | default deviation baseline **excludes the sample's own document** |
| Corpus | manual manifest only | TXT/Markdown parser with heading detection, cleaning, manifest generation |
| Engineering | 2 tests | 79 pytest tests across feature math, stats, corpus, profile, stylometry, benchmark evaluation, compare, PPL, visual report, review, and end-to-end |

### Migration notes from v0.1

- Punctuation columns were renamed and consolidated: `punct_comma_per_1k` → `comma_per_1k`, with analogous names for semicolon, colon, dash, and parentheses. Period, exclamation, question, bracket, and separate hyphen/dash columns are no longer separate features; punctuation diversity still covers the full mark set.
- `subordination_proxy_ratio` → `subordination_ratio`; `passive_voice_proxy_ratio` → `passive_voice_ratio`.
- Manifest `document_id`, `section_raw`, and `word_count` columns are preserved and extended.
- `textstat` is no longer required; readability uses the bundled syllable counter.
- Existing v0.1 feature CSVs load, but only columns that exist in the v0.6 registry are analysed. Re-extract for a complete v0.6 table.

## Scope and non-goals

**In scope:** descriptive measurement, author baselines, section comparisons, feature reliability, length sensitivity, redundancy, uncertainty reporting, and benchmark validation of those features.

**Out of scope:** deploying a detector, authorship-attribution decisions, detector evasion, single-feature judgments of authorship, and black-box "AI scores". Benchmark classifiers exist only to measure feature signal, not to certify text origin.

All outputs are descriptive. A robust z-score is a deviation measure, not a probability. See `ROADMAP.md` for the four-phase status.

## 1. Installation

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m spacy download en_core_web_sm
```

`en_core_web_sm` supplies POS tags and dependency parses. Without it, the extractor falls back to a blank English sentence segmenter: lexical, sentence, punctuation, and readability features still work, while syntax features are reported as missing.

PPL is an optional extra because a causal language model and PyTorch are heavy dependencies:

```bash
pip install -e ".[ppl]"
# or: pip install -r requirements-ppl.txt
```

For Parquet benchmark inputs, install the optional `benchmark` extra:

```bash
pip install -e ".[benchmark]"
# or: pip install -r requirements-benchmark.txt
```

The package exposes the `academic-stats` command. The `scripts/` wrappers work without installation and mirror the v0.1 entry points.

## 2. Quick start with the example corpus

The fastest path is one command, which parses the corpus, extracts features, runs E1–E6, and writes an HTML report:

```bash
academic-stats pipeline \
  --input-dir examples/corpus \
  --output-dir outputs/demo_pipeline \
  --author-id author_001 \
  --preset general

# Medical preset, with optional PPL:
academic-stats pipeline \
  --input-dir examples/medical_corpus \
  --output-dir outputs/medical_pipeline \
  --author-id author_001 \
  --preset medical \
  --with-ppl --ppl-model distilgpt2
```

Or run the stages separately:

```bash
academic-stats parse \
  --input-dir examples/corpus \
  --output-dir outputs/demo_corpus \
  --author-id author_001 \
  --source personal \
  --domain general \
  --license author_provided

academic-stats extract \
  --manifest outputs/demo_corpus/manifest.csv \
  --output outputs/demo_features.csv

academic-stats experiments \
  --features outputs/demo_features.csv \
  --manifest outputs/demo_corpus/manifest.csv \
  --output-dir outputs/demo_experiments \
  --bootstrap 500

academic-stats profile \
  --features outputs/demo_features.csv \
  --author-id author_001 \
  --output-dir outputs/demo_profile \
  --group-by section \
  --bootstrap 2000

academic-stats stylometry \
  --features outputs/demo_features.csv \
  --author-id author_001 \
  --output-dir outputs/demo_stylometry \
  --group-by section
```

The example corpus contains three short, synthetic academic papers with six sections each. A separate synthetic clinical paper exercises the medical preset. These are smoke tests, not evidence for any empirical claim.

## 3. Data layout

Raw files are never overwritten. `parse` writes new section-level text files and a manifest:

```text
raw_corpus/                    # untouched inputs
processed/
├── manifest.csv
├── parse_summary.json
└── sections/
    ├── paper_a__abstract.txt
    ├── paper_a__introduction.txt
    ├── paper_a__methods.txt
    └── ...
```

Each manifest row is one **document-section sample**. Required columns:

- `doc_id` — unique sample ID
- `text_path` — UTF-8 `.txt` / `.md` path, relative to the manifest
- `author_id` — stable pseudonymous author ID
- `source` — `personal`, `pmc_oa`, `arxiv`, ...
- `domain` — `computer_science`, `medicine`, ...
- `section` — `abstract`, `introduction`, `methods`, ...
- `license` — provenance or permission label

Optional columns: `document_id`, `version`, `date`, `language`, `section_raw`, `word_count`, `split`, `notes`.

`document_id` groups section samples from the same paper. It is the unit for document-level bootstrap and leave-one-document-out checks.

See `data/manifest.example.csv`.

### Corpus parsing rules

- Markdown: a lone H1 is treated as the paper title; the most common heading level below it defines sections. Subsections are merged into their parent section, with heading markup removed from the prose.
- Plain text: common academic headings (case-insensitive, optional numbering) and short all-caps headings are detected. Unknown custom headings can be mapped with `--section-map mapping.json`.
- References, acknowledgements, and appendices are excluded by default (`--keep-excluded` to retain them).
- Markdown links keep their text and drop URLs; images, fenced code blocks, emphasis markers, and table rows are removed by default.
- Sections below `--min-words` (default 20) are skipped and recorded in `parse_summary.json`.

For PMC OA, use the official PMC / BioC / OAI-PMH interfaces and check each article's licence. Do not scrape pages in bulk or assume that all PMC content is reusable. arXiv is not uniformly licensed either.

## 4. Feature set (55 features)

| Group | Count | Examples |
| --- | --- | --- |
| Lexical | 10 | TTR, MATTR-50, MTLD, HD-D-42, hapax ratio, mean word length, function-word ratio, rare-word token ratio, unigram entropy |
| Probabilistic | 7 | bigram entropy, trigram repetition, token-frequency skewness, vocabulary growth at 25/50/75% |
| Sentence | 13 | mean / median / SD / CV / min / max / P10 / P25 / P75 / P90 / skewness / kurtosis |
| Syntax | 15 | dependency distance/depth, subordination, passive voice, 10 POS ratios |
| Punctuation | 6 | comma, semicolon, colon, dash, parentheses per 1k words; punctuation diversity |
| Readability | 4 | Flesch Reading Ease, Flesch-Kincaid grade, Gunning Fog, syllables per word |

PPL is not one of the 55 core features. It is computed by the optional language-model analyzer (section 12) because it depends on a specific model, tokenizer, and context window. Entropy is part of the core feature set.

Every definition lives in `src/academic_stats/definitions.py` and is exported by:

```bash
academic-stats dictionary --output outputs/feature_dictionary.csv
```

Key implementation choices:

- **MTLD** uses the 0.72 TTR threshold with forward/backward averaging and is undefined below 50 tokens.
- **HD-D** uses a 42-token sample and is undefined below 42 tokens.
- **MATTR** uses 50-token windows and falls back to TTR for shorter samples.
- **Entropy** is empirical frequency entropy in bits, not language-model conditional entropy.
- **Readability** uses a bundled rule-based syllable counter (`syllables.py`); it is an approximation, not a pronunciation dictionary.

## 5. Commands

```text
academic-stats parse       Split TXT/Markdown into sections and build a manifest
academic-stats extract     Extract features for every manifest row
academic-stats profile     Build an author-level descriptive profile
academic-stats stylometry  Build/export a profile, check target text, consistency
academic-stats review      Paragraph-level profile review with explainable suggestions
academic-stats verify-revision  Check fact tokens between original and revised text
academic-stats review-record   Append an applied revision to the JSONL log
academic-stats benchmark   Prepare datasets, synthesize fixtures, run validation
academic-stats sections    Compare feature distributions across section labels
academic-stats experiments Run E1–E6 and write the full report bundle
academic-stats ppl         Score documents with a fixed causal language model
academic-stats visual      Build a self-contained HTML visual report
academic-stats pipeline    Parse → extract → experiments → optional PPL → HTML
academic-stats dictionary  Export the feature registry with definitions
academic-stats version     Print the package version
```

`extract` writes `<output>_errors.csv` if individual files fail. It does not stop the batch.

## 6. Experiments

The `experiments` command produces `report.md`, per-experiment CSVs, `experiment_metadata.json`, and optional plots. PPL is analyzed separately because it is model-relative; see section 12.

| ID | Question | Method | Main outputs |
| --- | --- | --- | --- |
| E1 | Is extraction reproducible? | Extract sampled documents twice; compare every feature | `e1_mismatches.csv`, metadata |
| E2 | How much do documents differ? | **ICC(1) variance decomposition** with cluster bootstrap CI; exploratory Kruskal-Wallis by document with BH-FDR | `e2_document_variance.csv`, `e2_document_*.csv` |
| E3 | How much do sections differ? | Kruskal-Wallis by section, effect sizes, BH-FDR | `e3_section_*.csv` |
| E4 | Which features depend on length? | Spearman correlation with `word_count`, CI, BH-FDR, quartile stratification | `e4_length_*.csv` |
| E5 | Which features are redundant? | Spearman correlation matrix, redundant pairs, union-find clusters | `e5_*.csv` |
| E6 | How stable is an author profile? | Leave-one-document-out medians and z-score consistency | `e6_lodo_*.csv` |

### Statistical conventions

- **Bootstrap:** percentile intervals over samples or documents, seeded (`--seed`, default 42), default 500 resamples for experiments and 2000 for profiles.
- **Between-document ICC:** one-way random-effects ICC(1) with documents as clusters and sections as nested observations; cluster bootstrap CI. It is a variance-share measure, clipped to [0, 1]. Heterogeneity labels (low <0.10, moderate 0.10–0.30, high ≥0.30) are heuristic.
- **Effect sizes:** rank epsilon squared `H·(n+1)/(n²−1)` and eta squared `(H−k+1)/(n−k)`, clipped to [0, 1]. Labels use 0.01 / 0.06 / 0.14 as heuristic thresholds.
- **Multiple comparisons:** Benjamini-Hochberg FDR within each experiment family; both raw `p_value` and `q_value` are reported.
- **Length sensitivity:** |ρ| ≥ 0.5 is labeled high, 0.3–0.5 moderate. Labels describe association, not causation.
- **Robust z:** `(x − median) / (1.4826·MAD)`, falling back to `IQR/1.349`. Degenerate scales return NaN.
- **Profile deviations:** by default the baseline excludes the scored sample's whole document. If the remaining group is too small, the pooled baseline is used, then the full profile; `self_inclusive_features` records the latter.
- **Redundancy clusters:** features connected by |ρ| ≥ threshold (default 0.9). The representative is the member with the lowest mean absolute correlation to the rest of its cluster.
- **Feature shortlist:** a heuristic subset excluding high missingness (>20%), mechanical/high length dependence, and redundant non-representatives. It is not a validated psychometric scale.

### Reading the report

Start with E4. If a feature is strongly determined by length, do not use it to compare texts of different lengths without matching or stratification. Then check E5: highly correlated features add little independent descriptive value. E6 tells you whether the author profile is stable enough to interpret; with fewer than ten independent documents, report medians and intervals descriptively.

## 7. Author profiles

```bash
academic-stats profile \
  --features outputs/features.csv \
  --author-id author_001 \
  --output-dir outputs/profile_author_001 \
  --group-by section \
  --bootstrap 2000
```

`--group-by` accepts `none`, `section`, or `document_id`.

Outputs:

```text
profile_summary.csv        robust summaries for __all__ and each group
document_deviations.csv    robust z per sample + baseline metadata
lodo_stability.csv         leave-one-document-out median stability
lodo_z_consistency.csv     full-profile vs LOO z inflation
profile_metadata.json      parameters, scope counts, warnings
profile_report.md          human-readable summary
```

Profiles must be interpreted by section and text type. A Methods section and a Discussion section have different baseline distributions; pooling them can turn document structure into apparent style differences.

### Personal Stylometry Engine

`stylometry` turns the profile into a portable engine. It can build/export a profile, check a new text or a target manifest, and compute internal consistency:

```bash
# Build profile + internal consistency matrix
academic-stats stylometry \
  --features outputs/features.csv \
  --author-id author_001 \
  --output-dir outputs/stylometry_author_001 \
  --group-by section

# Check a new section against the methods baseline
academic-stats stylometry \
  --profile outputs/stylometry_author_001/stylometry_profile.json \
  --features outputs/features.csv \
  --output-dir outputs/stylometry_check \
  --text my_new_methods.txt \
  --section methods

# Batch-check a target manifest
academic-stats stylometry \
  --profile outputs/stylometry_author_001/stylometry_profile.json \
  --output-dir outputs/stylometry_batch \
  --target-manifest data/target_manifest.csv
```

Outputs:

```text
stylometry_profile.json            versioned profile with quantile grids + definitions
stylometry_summary.csv             flattened baseline summary
document_distances.csv             leave-one-document-out distances and percentiles
consistency_matrix.csv             pairwise document distance matrix
document_medians.csv               document-level feature medians
target_comparisons.csv             one row per checked text
target_feature_explanations.csv    per-feature z, percentile, direction, explanation
stylometry_report.md / .html       human-readable and self-contained reports
stylometry_metadata.json           inputs, settings, outputs, warnings
```

Key design choices:

- **Style distance excludes mechanical length features** (`word_count`, `type_count`, `sentence_count`) so a longer document is not automatically treated as a style deviation. `profile_distance_all` is reported separately.
- **Target percentiles are empirically calibrated** against the author's own leave-one-document-out distances, not against a theoretical distribution. The reference distances are stored in the profile JSON, so a reloaded profile can calibrate checks without the original feature table.
- **Section scope** is used when it has enough baseline samples; otherwise the pooled baseline is used and the selected scope is recorded.
- **Small section baselines** use the pooled scale when the section scale would be unstable; `scale_source` in the explanations CSV records the choice.
- **For a document already in the profile**, prefer `document_distances.csv` over target checks; the target check uses the full profile and can include the document itself.
- Use `--source` and `--domain` to keep personal baseline and external reference corpora separate.

The profile JSON is the exchange format for later agent work. It is schema-versioned and contains exact feature definitions, so explanations remain stable even if a downstream component changes.

## 8. Reproducibility

- Extraction is deterministic for a fixed spaCy model and input text; E1 verifies this.
- `experiment_metadata.json` records package/library versions, seed, bootstrap count, input paths, and SHA-256 hashes.
- All randomness is seeded; the core extraction and analysis are offline. PPL may download model weights on first use; `--local-files-only` enforces a cached model.
- Raw text is never modified; parsed sections are new files under the output directory.
- Plot generation is optional (`--no-plots`) and uses the non-interactive Agg backend.

## 9. Project structure

```text
src/academic_stats/
├── definitions.py   feature registry and formulas
├── features.py      deterministic extraction
├── syllables.py     rule-based syllable counter
├── data.py          manifest / feature-table loading and validation
├── corpus.py        TXT/Markdown section parsing
├── stats.py         bootstrap, robust statistics, BH, effect sizes
├── profile.py       author profiles, LOO deviations, stability
├── stylometry.py    portable profiles, target checks, consistency matrix
├── compare.py       ICC, group comparisons, length, redundancy, quality
├── experiments.py   E1–E6 orchestration
├── benchmark.py     dataset adapters and synthetic benchmark fixture
├── benchmark_eval.py leakage-aware five-experiment evaluation
├── benchmark_report.py benchmark Markdown report
├── review.py        paragraph review, revision log, fact preservation
├── ppl.py           fixed-causal-LM perplexity analyzer
├── visual.py        self-contained HTML report
├── report.py        Markdown reports
├── plots.py         optional figures
└── cli.py           command-line interface
```

## 10. Testing

```bash
pytest
```

The suite covers known-value feature checks, empty/short-text behavior, parser-dependent features, manifest validation, Markdown/plain-text parsing, medical section aliases, bootstrap/BH/effect-size math, LOO deviation and stability behavior, stylometry profile round-trips, target explanations, consistency matrices, benchmark ingestion and grouped evaluation, redundancy clustering, PPL windowing/aggregation, HTML report generation, paragraph segmentation and review outputs, revision logging, fact-token diffs, and an end-to-end run on the example corpus.

## 11. Methodological cautions

1. Section samples from one document are **not independent**; document-level resampling is preferred, and E2/E3 are exploratory.
2. A single author needs enough independent documents before a profile is interpretable. The default warning threshold is 10 documents.
3. Do not mix personal baseline texts with PMC/arXiv reference corpora in one profile. Store `source` and `license` separately.
4. Keep paper versions in the same split (`document_id`) to avoid leakage in later modelling.
5. Do not treat readability metrics as author ability or text-origin evidence.
6. Length-sensitive features require length matching or stratified analysis (see E4).
7. PPL must pin the model, tokenizer, revision, window, and stride; it is not comparable across arbitrary models.

## 12. Language-model probability (PPL)

PPL is a separate, optional analyzer because it depends on a specific causal language model and tokenizer.

```bash
academic-stats ppl \
  --manifest outputs/demo_corpus/manifest.csv \
  --output-dir outputs/ppl \
  --model distilgpt2 \
  --revision main \
  --window 1024 \
  --stride 512
```

Outputs:

```text
ppl_samples.csv      one row per manifest sample (section)
ppl_documents.csv    token-weighted aggregate per document
ppl_sections.csv     token-weighted aggregate per section
ppl_errors.csv       per-file failures, when present
ppl_metadata.json    model, revision, tokenizer, device, window, stride, hashes
```

Scoring rule, for tokens \(t_1 \ldots t_T\):

- \(\mathrm{PPL} = \exp\left(-\frac{1}{T}\sum_{i=1}^{T}\log p(t_i \mid t_{<i})\right)\)
- \(\mathrm{bits/token} = -\frac{1}{T}\sum_i \log_2 p(t_i \mid t_{<i})\)

The first token has no left context and is not scored. Long documents use overlapping windows; only newly covered tokens are counted, so each token contributes exactly once. The metadata records the effective window (capped at the model context) and stride.

**Interpretation:** lower PPL means the fixed model finds the text more predictable. PPL is not an AI-origin probability, and values are not comparable across models, tokenizers, context windows, or strides. Report the exact configuration with every result. For biomedical English, a domain model such as BioGPT can be selected with `--model`, but it is not interchangeable with a general model.

PPL installation:

```bash
pip install -e ".[ppl]"
```

## 13. Medical preset and one-command pipeline

`--preset medical` adds clinical heading aliases on top of the general IMRaD vocabulary:

- `Patients and Methods`, `Study Design`, `Study Population`, `Statistical Analysis`, `Ethics Statement` → `methods`
- `Strengths and Limitations`, `Clinical Implications` → `discussion`
- standard `Abstract`, `Introduction`, `Results`, `Discussion`, `Conclusion` remain unchanged

Example:

```bash
academic-stats pipeline \
  --input-dir examples/medical_corpus \
  --output-dir outputs/medical_pipeline \
  --author-id author_001 \
  --preset medical \
  --with-ppl --ppl-model distilgpt2
```

The pipeline runs:

1. section parsing and manifest generation,
2. feature extraction,
3. experiments E1–E6,
4. optional PPL scoring,
5. a self-contained HTML report.

Outputs are written under `outputs/medical_pipeline/` as `corpus/`, `features.csv`, `experiments/`, `ppl/`, and `visual_report.html`.

## 14. Visual report

```bash
academic-stats visual \
  --features outputs/demo_features.csv \
  --experiments-dir outputs/demo_experiments \
  --ppl outputs/ppl/ppl_samples.csv \
  --output outputs/visual_report.html
```

The HTML report is self-contained: figures are embedded as base64 PNGs, so it opens offline and has no CDN dependency. It includes:

- dataset cards and feature coverage,
- section-median heatmap and within-section boxplots,
- length-sensitivity bars and scatters,
- Spearman redundancy heatmap,
- E2 ICC and E3 section-test tables,
- PPL by section and length (when supplied),
- the descriptive feature shortlist and guardrails.

A synthetic medical example is available at `examples/medical_corpus/clinical_study.md`.

## 15. Benchmark adapters and validation

Phase 3 adds a leakage-aware evaluation layer. No benchmark dataset is bundled; adapters expect a local CSV/JSONL/JSON/Parquet table (or directory) and respect the source licence. Parquet requires `pip install -e ".[benchmark]"`.

### 15.1 Prepare a dataset

```bash
academic-stats benchmark prepare \
  --input data/raid/train.jsonl \
  --preset raid \
  --output-dir benchmarks/raid \
  --sample 20000 \
  --column-map column_map.json \
  --label-map label_map.json
```

Use `--sample` for large corpora; sampling is simple random before filtering and uses `--seed`. `--input` accepts one table or a directory of CSV/JSONL/JSON/Parquet files, which are concatenated.

Presets: `generic`, `raid`, `mgt_academic`, `medaid_ml`, `miccai_biomedical`. A local example is `data/benchmark.example.csv`. Presets are candidate column-name heuristics, not hard-coded guarantees; use `--column-map` for the exact local schema. If a label column is absent, the adapter can derive the label from a model column (`human` vs a generator name) or from `--default-label`.

| Benchmark | Typical local fields | Adapter notes |
| --- | --- | --- |
| RAID | `id`, `source_id`, `model`, `decoding`, `attack`, `domain`, `generation` | `model='human'` becomes the human label; `source_id` groups human/AI pairs. Public RAID-test may lack labels. |
| MGT-Academic | `text`, `label`, `domain/category`, `model` | 16 academic categories; use `--column-map` if the local mirror renames fields. |
| MedAID-ML | `text`, `target` (0/1), `source` (HUMAN/gpt4o/mistral/llama), `language`, `hash` | Preset maps `target`→label, `source`→model, `hash`→document_id; multilingual language slices are reported. |
| MICCAI/biomedical | `text`, `label`, optional domain/section | Use a local manifest or CSV with an explicit label column. |

Official starting points (check licences and revisions before downloading):

- RAID: <https://github.com/liamdugan/raid>
- MGT-Academic / MGTBench-2.0: <https://github.com/Y-L-LIU/MGTBench-2.0>
- MedAID-ML: <https://github.com/Padraig20/MedAID-ML>

The core feature set targets English academic prose. For multilingual MedAID-ML, evaluate one language at a time with `--language en` (and document that non-English results are outside the current tokenizer/POS assumptions). The repository bundles no benchmark data.

Outputs a canonical `benchmark_manifest.csv` plus `texts/` and `benchmark_metadata.json`. Then extract features as usual:

```bash
academic-stats extract \
  --manifest benchmarks/raid/benchmark_manifest.csv \
  --output benchmarks/raid/features.csv
```

### 15.2 Synthetic smoke fixture

```bash
academic-stats benchmark synth --output-dir benchmarks/synthetic --n-human 40 --n-ai 40
```

This fixture is only for testing the evaluation pipeline. It is labelled synthetic in the report and must not be cited as empirical evidence.

### 15.3 Evaluate

```bash
academic-stats benchmark evaluate \
  --features benchmarks/raid/features.csv \
  --output-dir benchmarks/raid/results \
  --group-column document_id \
  --n-splits 5 \
  --bootstrap 500 \
  --language en
```

Five experiment families:

1. **Univariate separability** — per-feature AUC, bootstrap CI, Mann-Whitney p, BH q, Cliff's delta.
2. **Grouped cross-validation** — document-level folds; L2 logistic regression and an interpretable univariate baseline.
3. **Length-controlled bands** — AUC within word-count quartiles.
4. **Domain/section transfer** — leave-one-domain-out and leave-one-section-out.
5. **Attack slices** — AUC by perturbation type when an `attack` column exists.

Ablations compare all features, style-only features, each feature group alone, and all-minus-group. PPL can be merged with `--ppl` when a `ppl_samples.csv` is available.

Outputs: `benchmark_report.md` and a self-contained `benchmark_report.html`, plus descriptives, separability, model metrics, predictions, length bands, domain/section/language transfer, attack slices, ablation table, and `benchmark_metadata.json`.

### 15.4 What counts as validation

Use real, licensed data for claims. The synthetic fixture only proves that ingestion, grouped splits, metrics, and reports run. Report group leakage controls, class balance, domain/length slices, and uncertainty together; a single AUC is not a detector certification.

## 16. Phase 4: paragraph review and scientific-fact preservation

`review` segments a paper into section-aware paragraphs, compares each paragraph with the author profile, adds within-paper consistency and repetition checks, and writes explainable suggestions plus a revision log.

```bash
academic-stats review \
  --paper examples/review_target.md \
  --profile outputs/stylometry_author_001/stylometry_profile.json \
  --output-dir outputs/review \
  --preset general \
  --max-suggestions 2
```

Outputs:

```text
review_report.html / .md          readable report with diagnostics and protocol
paragraph_review.csv              per-paragraph metrics, distance, reliability, top feature
paragraph_feature_details.csv     long-form observed/baseline/z/percentile explanations
paper_consistency.csv             paragraph vs. its own section median
repeated_phrases.csv              repeated content n-grams across paragraphs
suggestions.csv                   evidence-linked, direction-aware suggestions
revision_log.jsonl                proposed suggestions with paragraph hashes
review_metadata.json              counts, profile author, warnings, outputs
```

Design choices:

- Paragraph IDs are stable and location-aware: `S02P003` is section 2, paragraph 3.
- Style distance excludes mechanical length features; the all-feature distance is reported separately.
- Paragraphs under 50 words are low reliability; under 100 are moderate.
- Suggestions only target non-mechanical features with `|robust z| >= 2`, are direction-aware, capped per paragraph, and always require preserving numbers, citations, hedges, and claims.
- Degenerate floor-scale features are excluded from review diagnostics.
- Repetition is reported, never automatically paraphrased.
- The engine never rewrites the manuscript; edits require human approval.

### Fact-preservation verification

```bash
academic-stats verify-revision \
  --original manuscript.md \
  --revised manuscript_revised.md \
  --output-dir outputs/fact_check
```

`verify-revision` compares numbers, bracketed/author-year citations, all-caps abbreviations, hedges, and negation. A number or citation change is **critical** and exits with code `2`; abbreviation, hedge, or negation changes are warnings. The report also lists paragraph-level changes when paragraph counts align.

```bash
academic-stats review-record \
  --log outputs/review/revision_log.jsonl \
  --suggestion-id SUG-0004 \
  --paragraph-id S02P001 \
  --original original_paragraph.txt \
  --revised revised_paragraph.txt \
  --note "Split one sentence; meaning unchanged"
```

The appended entry records before/after SHA-256 hashes, word counts, status, note, and the fact-check result. The checker is a regex-based safety net, not a semantic proof; it does not inspect tables, figures, equations, or meaning.

## 17. Agent Skill package

The self-contained skill is published in the general skills repository at [`lanshi17/my-skills`](https://github.com/lanshi17/my-skills/tree/main/academic-writing-authenticity) (and distributed as a separate zip):

```text
SKILL.md                 agent instructions and guardrails
scripts/                 build_profile, review_paper, verify_revision, record_revision
lib/academic_stats/      vendored analyzer (no install required)
references/              workflow, guardrails, suggestion policy, fact preservation
examples/                example paper and profile
```

It is descriptive by construction: no AI-origin probability, no authorship decision, no detector evasion, and no automatic manuscript rewriting.
