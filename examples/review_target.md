# Evidence-Aware Retrieval for Clinical Question Answering

## Abstract

Clinical question answering systems often retrieve a small evidence packet and then answer from that packet. We study how packet sufficiency changes answer accuracy and citation precision in a controlled setting. Across three model families, citation precision fell more sharply than answer accuracy when the packet was incomplete. The results suggest that evidence sufficiency should be manipulated explicitly in evaluation.

## Introduction

Clinical question answering has become a common application of large language models, and many recent systems combine a retriever with a generator so that answers can be grounded in a small set of passages, which is intended to make the output easier to verify, but the evaluation of such systems often focuses on answer accuracy alone and does not ask whether the cited passage actually supports the claim, which means that a model can appear accurate while its evidence trail remains weak, and this gap matters in clinical workflows where a reader must be able to trace a recommendation back to a source document and judge whether the source is sufficient for the question at hand.

We therefore evaluate answer accuracy and citation precision under three evidence conditions. Prior work has studied retrieval quality and answer correctness separately [1]. We ask whether the two metrics diverge when the packet is only partially sufficient. Our protocol treats abstention as a valid response when the evidence does not support an answer.

The same clinical workflow motivates the citation metric. A clinician may accept a correct answer without inspecting its evidence, yet a correct answer supported by the wrong passage can still mislead a later reader. Citation precision is therefore reported separately from accuracy [2]. We do not claim that either metric measures clinical safety.

## Methods

We assembled 180 questions from open-access guideline summaries. Each question was paired with a sufficient packet, a partial packet, and an irrelevant packet. Packets were matched for length and reading difficulty. Two annotators labelled every answer for correctness, citation precision, and appropriate abstention. Disagreements were resolved by discussion, and the annotation guide was fixed before the main run.

Models were queried with a fixed prompt at temperature zero. We report bootstrap intervals over questions and apply Benjamini-Hochberg correction across model comparisons. Citation precision is the fraction of cited passages that directly support the corresponding claim. The primary outcome was measured at baseline and at twelve weeks in every consenting participant. The primary outcome was measured at baseline and at twelve weeks again at the final visit.

## Results

Answer accuracy fell by 12 percentage points under partial evidence, while citation precision fell by 24 points. The gap was largest for the smallest model, which often produced a correct answer with an unsupported citation. In the irrelevant condition, abstention rates ranged from 38% to 72%. Several models cited passages that contradicted their own answer.

Positional sensitivity was modest but detectable. Moving a supporting passage from first to last reduced citation precision by about three points. The effect was larger for questions with two plausible passages. These results suggest that evidence grounding should be reported separately from answer accuracy.

## Discussion

Our findings complicate the practice of ranking clinical models by accuracy alone. A model that answers correctly without citing the right evidence may still be unreliable in a workflow that expects traceability. The drop in citation precision under partial evidence is consistent with a reading strategy that anchors on the first plausible passage and stops searching. This interpretation is speculative, and our design cannot separate reading strategy from prompt sensitivity.

The evidence corpus is small and drawn from one licence family, so domain coverage is limited. Future work should test whether citation training improves grounding without degrading abstention. The released protocol is intended as a descriptive measurement tool, not a certification standard.
