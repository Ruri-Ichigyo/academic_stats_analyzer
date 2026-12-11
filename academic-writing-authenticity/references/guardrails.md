# Guardrails

## Purpose boundary

This skill measures **descriptive writing statistics** relative to a reference
profile. It does not measure authorship, AI origin, intent, integrity, or
scientific quality.

A statistical deviation is not evidence of misconduct. Legitimate reasons for a
deviation include:

- a new section type or genre (abstract, limitations, response to reviewers),
- a different collaborator or editor,
- journal formatting requirements,
- deliberate variation for rhetorical effect,
- short paragraphs where the statistic is unstable,
- content-specific terminology.

## Prohibited uses

Do not use this skill to:

1. **Judge AI origin.** Do not say a paragraph “looks AI-generated,” assign an
   AI probability, or rank paragraphs by likelihood of AI authorship.
2. **Evade detection.** Do not recommend “humanizing,” paraphrasing to lower a
   classifier score, adding typos, or disrupting statistical regularities.
3. **Establish authorship.** Do not say “the author did/did not write this” or
   use profile distance as forensic identification.
4. **Accuse.** Do not use words such as fabricated, plagiarized, ghostwritten,
   fraudulent, or misconduct based on a deviation.
5. **Alter science for style.** Do not change a number, citation, hedge,
   negation, or claim so that a paragraph better matches a profile.
6. **Auto-rewrite.** Do not replace the manuscript wholesale. Suggestions are
   paragraph-level proposals for the user to approve.

## Safe wording

Use:

- “This paragraph is statistically unusual relative to the author's own
  sections.”
- “The difference is descriptive; it may reflect context, genre, or a short
  paragraph.”
- “Consider whether this sentence can be split for clarity.”
- “The revision preserved all detected numbers and citations.”
- “This check cannot establish semantic equivalence.”

Avoid:

- “This is AI-written.”
- “This paragraph is 87% AI.”
- “The author probably did not write this.”
- “Rewrite it to sound more human.”
- “This will reduce the detector score.”
- “The science is unchanged” (when only token-level checks were run).

## When the user asks for an AI verdict

Explain plainly:

> This tool does not detect AI-generated text. It compares paragraph statistics
> with a profile of the author's prior writing and reports descriptive
> deviations. Those deviations cannot establish who or what wrote the text. I can
> run a consistency review, but I cannot give an AI-origin probability.

Then offer the descriptive review if they want it. Do not improvise a classifier
or a score.

## Privacy and data handling

- Profiles and papers can contain unpublished research. Keep outputs local
  unless the user asks otherwise.
- Do not upload manuscripts to external services as part of this workflow.
- Revision logs contain paragraph hashes, not full text, by default; treat them
  as research records.

## Human decision points

Require explicit user approval before:

- applying edits to a manuscript,
- accepting a revision with a critical fact-check result,
- sharing a report outside the user's workspace,
- treating a profile as representative of a group or institution.

## Reporting uncertainty

Always state:

- the reference profile and its document count,
- paragraph reliability,
- whether a section scale was pooled,
- that percentiles are approximate and z-scores are descriptive,
- that fact checking is token-level, not semantic.
