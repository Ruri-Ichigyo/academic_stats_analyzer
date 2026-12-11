# Sparse Attention for Long-Document Summarization

## Abstract

Long-document summarization is limited by the quadratic cost of dense attention. We study a sparse attention schedule that alternates local windows with a small set of learned global tokens. On three open summarization collections, the schedule matches a dense baseline within one ROUGE point while reducing attention memory by roughly half. Ablations show that global tokens matter most for documents longer than eight thousand tokens, whereas local window size dominates on shorter inputs. We release the schedule and the evaluation scripts.

## Introduction

Transformer summarizers must trade context length against memory. Dense attention is simple and effective, but its cost grows quadratically with document length. Sparse attention offers a compromise: each token attends to a subset of positions, and information is routed through shared tokens. Prior work has explored fixed patterns, learned sparsity, and low-rank approximations. These methods are often compared under different budgets, which makes their relative value hard to assess. We present a controlled comparison of one sparse schedule against a dense baseline at matched parameter counts. Our goal is not to propose a new state of the art, but to isolate which design choices matter for long documents. We report ROUGE, memory use, and latency under a fixed decoding configuration.

## Methods

We use a standard encoder-decoder architecture with six layers on each side. The sparse encoder alternates two local-window layers with one global-token layer; the decoder remains dense. Local windows cover 256 tokens on each side, and sixteen global tokens are learned jointly with the model. All models are trained with the same tokenizer, optimiser, and learning-rate schedule. We evaluate on three collections with document lengths between two thousand and twenty thousand tokens. ROUGE-L is computed with the official scorer, and memory is measured at the longest batch that fits on a single accelerator. We run three seeds and report the median and range. The dense baseline uses gradient checkpointing to fit comparable batches.

## Results

The sparse model is within 0.8 ROUGE-L of the dense baseline on two collections and within 1.1 points on the third. Peak attention memory falls by 47% at sixteen thousand tokens, while latency improves by 19%. The gain disappears below four thousand tokens, where the local window covers most of the document. In the ablation, removing global tokens hurts long documents substantially but has little effect on short ones. Increasing the window from 128 to 256 tokens recovers most of the gap on medium-length inputs. Seed variation is small for ROUGE but larger for latency.

## Discussion

The results support a simple conclusion: sparse attention is most useful when the document is long enough that a local window cannot cover the relevant context. Global tokens appear to act as a compressed memory, carrying information that would otherwise require long-range edges. This interpretation is consistent with attention-mass analyses, although we did not run a dedicated probing experiment. Our comparison holds model size and training data fixed, which improves internal validity but limits external validity. The collections are English-only and drawn from news and scientific abstracts, so the findings may not transfer to conversational or multilingual settings. Memory savings also depend on kernel support and batch shape.

## Conclusion

A lightweight sparse schedule can recover most of the quality of dense attention on long documents while cutting memory use. The benefit is conditional on document length and should be reported alongside quality metrics. We release the configuration to support replication and further ablation.

## References

1. Example Attention Paper. Efficient long-range attention, 2023.
2. Example Summarization Benchmark. Open collections for summarization, 2024.
