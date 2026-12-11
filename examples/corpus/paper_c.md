# A Reproducible Pipeline for Variant Prioritisation

## Abstract

Variant prioritisation pipelines combine annotation, filtering, and ranking, yet published configurations are rarely reproducible end to end. We describe a containerised pipeline that records every annotation source, version, and filter threshold in a single manifest. On a public benchmark, the pipeline recovers 82% of known pathogenic variants at a false-positive rate of 12%. Re-running the pipeline with pinned resources produces identical rankings, and swapping one annotation source changes the top twenty candidates for a quarter of the probands. The manifest and container definitions are released with the benchmark.

## Introduction

Clinical exome analysis produces thousands of candidate variants, most of which are benign. Prioritisation software reduces this set using population frequency, predicted impact, inheritance, and phenotype similarity. Although individual tools are well documented, complete pipelines are often described only in prose. Critical details, such as transcript selection and the order of filters, are buried in scripts that are not archived. This makes it difficult to compare methods or to audit a clinical result months later. We built a pipeline that treats configuration as data: every source and threshold is written to a manifest, and every run emits a signed report. We evaluate reproducibility and sensitivity on a public benchmark, and we show how a single source change propagates to the ranking.

## Methods

The pipeline has four stages: annotation, quality filtering, inheritance-aware ranking, and report generation. Annotation sources are pinned by release identifier and checksum. Filtering removes variants below a read-depth threshold and above a population-frequency ceiling; both thresholds are manifest fields. Ranking combines a phenotype similarity score with a conservation score and an inheritance prior. We evaluate on 96 probands with known causal variants. Each proband is processed with the primary configuration and with three leave-one-source-out configurations. Rankings are compared by top-k overlap. The container is rebuilt twice from the same manifest to test reproducibility.

## Results

The primary configuration recovers 82% of known pathogenic variants within the top twenty candidates, with a false-positive rate of 12%. Top-twenty overlap between the two rebuilds is 100%, confirming that pinned resources remove run-to-run drift. Removing the phenotype source reduces recall by 9 points and changes the top twenty for 24% of probands. Removing the conservation source has a smaller effect on recall but changes the ranking for 18% of probands. The inheritance prior matters most for recessive cases. Runtime is dominated by annotation, which accounts for roughly 70% of wall-clock time.

## Discussion

The experiment shows that reproducibility is achievable without freezing the entire software stack. Pinning annotation releases and writing thresholds to a manifest captured the details that prose descriptions usually omit. The leave-one-source-out analysis also reveals that different sources affect different probands, which argues against reporting a single aggregate score without stratification. Our benchmark is modest in size and enriched for well-characterised Mendelian cases. The pipeline has not been tested on somatic data or on cohorts with substantial ancestry imbalance. Those settings may require different frequency ceilings and additional calibration.

## Conclusion

Configuration-as-data makes variant prioritisation auditable and reproducible. The pipeline is a descriptive engineering contribution, not a clinical validator, and it should be adapted with local review before use in care.

## References

1. Example Genomics Consortium. Public variant benchmark, 2025.
2. Example Pipeline Authors. Container practices for bioinformatics, 2024.
