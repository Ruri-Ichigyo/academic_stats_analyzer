# Suggestion Policy

Suggestions are deterministic, rule-based, direction-aware, and capped. They
are designed to start a human review, not to optimize a metric.

## Eligibility

A feature becomes a suggestion candidate when:

1. it is not a mechanical length feature (`length_mechanical == False`),
2. `abs_z >= 2.0` against the author's section baseline,
3. it has a rule in the table below,
4. direction-aware advice is meaningful (benign directions return no advice),
5. `scale_source != "floor"` (degenerate near-zero scales are excluded),
6. it survives the per-paragraph cap.

Priority:

- **high** — `abs_z >= 3.0`
- **medium** — `2.0 <= abs_z < 3.0`
- **low** — repetition-only findings

Default cap: 2 profile suggestions per paragraph, plus up to 5 repeated-phrase
findings assigned to the first paragraph. The cap is configurable with
`--max-suggestions`.

## Direction-aware rules

| Feature | Positive z (above baseline) | Negative z (below baseline) |
| --- | --- | --- |
| `sentence_length_mean` | Sentences longer; check splitting | Sentences shorter; check choppiness |
| `sentence_length_cv`, `sentence_length_sd` | More variation; check intent, do not flatten | More uniform; vary only for clarity |
| `ttr`, `mattr_50`, `mtld`, `hdd_42` | Higher diversity; check unnecessary paraphrase | Lower diversity; check repetition |
| `passive_voice_ratio` | More passive; consider active voice | No suggestion (benign direction) |
| `mean_dependency_distance` | Longer dependencies; consider unpacking | Shorter; check fragmented relations |
| `mean_dependency_depth`, `max_dependency_depth` | Deeper nesting; consider splitting | Shallower; check over-fragmentation |
| `comma_per_1k` | More commas; check splices | Fewer; check lists and clauses |
| `semicolon_per_1k` | More semicolons; check sentence boundaries | Fewer; check joined clauses, do not add mechanically |
| `flesch_reading_ease` | No suggestion (easier is not a problem) | Lower ease; check clarity |
| `flesch_kincaid_grade`, `gunning_fog` | Higher grade; check long sentences/jargon | No suggestion (simpler is not a problem) |

## What suggestions must preserve

Every profile suggestion ends with:

> Preserve numbers, citations, hedges, and claims.

This is not decoration. It is the condition under which the suggestion is valid.
If an edit would change a number, citation, hedge, negation, or claim, reject the
suggestion or ask the user.

## Within-paper consistency

When no profile suggestion exists for a paragraph, the engine may emit a
`consistency` suggestion if the paragraph differs from its own section's median
by `|z| >= 2` on a key metric. This check requires at least three paragraphs in
the section.

This is often more contextually valid than a global author baseline, because a
paper's own methods section may legitimately differ from the author's prior
methods sections.

## Repetition

Repeated content 5-grams across at least two paragraphs are reported. The
suggestion asks the user to confirm whether the repetition is intentional
standard terminology. It never recommends automatic synonym replacement.

## Reliability

Paragraphs under 50 words are `low` reliability; under 100 words are `moderate`.
Do not present a low-reliability deviation as a strong finding. Prefer
within-paper checks or ask for a longer excerpt.

## Non-goals

- No stylistic “fingerprint” score.
- No AI-origin probability.
- No authorship attribution.
- No detector optimization.
- No automatic manuscript rewriting.
- No claim that matching the profile improves scientific quality.
