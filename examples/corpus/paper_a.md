# Retrieval-Augmented Evaluation of Clinical Language Models

## Abstract

Clinical language models are often evaluated on static question-answer pairs, which poorly reflect the evidence-seeking workflow of real clinical staff. We introduce a retrieval-augmented evaluation protocol that pairs every question with a small, curated evidence set drawn from open-access guidelines. The protocol measures answer correctness, citation precision, and abstention behaviour under controlled evidence sufficiency. Across three model families, citation precision varied more than answer accuracy, suggesting that evidence grounding is a distinct capability rather than a by-product of scale. The benchmark and annotation guide are released for reproducibility.

## Introduction

Large language models are increasingly proposed as assistants for clinical evidence synthesis. Most published evaluations, however, ask a model to answer a question from memory and then score the answer against a reference string. This design conflates recall of medical facts with the ability to locate, read, and cite evidence. Clinicians rarely work from memory alone; they search guidelines, compare recommendations, and note uncertainty. An evaluation that ignores this process can reward confident but unsupported answers. We therefore study a retrieval-augmented setting in which the model receives a bounded evidence packet and must either answer with citations or abstain. Our contributions are a reproducible protocol, a licence-aware evidence corpus, and an analysis of how citation behaviour changes with evidence sufficiency. We do not claim that the protocol measures clinical safety.

## Methods

We assembled 240 questions from open-access guideline summaries. Each question was paired with three evidence packets: a sufficient packet, a partially sufficient packet, and an irrelevant packet. Packets were matched for length and reading difficulty to reduce obvious shortcuts. Two annotators labelled every answer for correctness, citation precision, and appropriate abstention; disagreements were resolved by discussion.

| Condition | Questions | Evidence passages | Mean words |
| --- | --- | --- | --- |
| Sufficient | 240 | 3 | 410 |
| Partial | 240 | 3 | 405 |
| Irrelevant | 240 | 3 | 398 |

Models were queried with a fixed prompt template and a temperature of zero. We report bootstrap intervals over questions and apply Benjamini-Hochberg correction across model comparisons. The annotation guide defines citation precision as the fraction of cited passages that directly support the corresponding claim.

### Prompt controls

The prompt asked for a short answer, a list of supporting passage identifiers, and an explicit abstention when the evidence was insufficient. We shuffled passage order across runs to test positional sensitivity.

## Results

Answer accuracy fell by 14 percentage points when the evidence packet was only partially sufficient, while citation precision fell by 27 points. The gap between the two metrics was largest for the smallest model, which often produced correct answers with unsupported citations. In the irrelevant condition, abstention rates ranged from 41% to 78%, and several models cited passages that contradicted their own answer. Positional sensitivity was modest but detectable: moving a supporting passage from first to last reduced citation precision by about four points. These results suggest that evidence grounding should be reported separately from answer accuracy.

## Discussion

Our findings complicate the common practice of ranking clinical models by accuracy alone. A model that answers correctly without citing the right evidence may still be unsafe in a workflow that expects traceability. The large drop in citation precision under partial evidence is consistent with a cursor-like reading strategy, in which models anchor on the first plausible passage and stop searching. This interpretation is speculative, and our design cannot separate reading strategy from prompt sensitivity. The evidence corpus is small and drawn from one licence family, so domain coverage is limited. Future work should test whether citation training improves grounding without degrading abstention.

## Conclusion

Retrieval-augmented evaluation exposes a capability gap that static benchmarks conceal. Citation precision and abstention should be measured alongside answer accuracy, and evidence sufficiency should be manipulated rather than assumed. The released protocol is intended as a descriptive measurement tool, not a certification standard.

## References

1. Example Guideline Consortium. Open clinical guidance, 2024.
2. Example Methods Group. Annotation practice for evidence grounding, 2025.
