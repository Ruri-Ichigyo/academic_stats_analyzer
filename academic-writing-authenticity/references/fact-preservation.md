# Fact Preservation Reference

The checker is a token-level safety net. It catches common accidental changes;
it does not prove semantic equivalence.

## Categories

| Category | What is extracted | Severity |
| --- | --- | --- |
| Numbers | Digit sequences with optional commas/decimals and a short unit (`%`, `mg`, `ml`, `years`, `patients`, ...) | **Critical** |
| Citations | Bracketed numeric citations, author-year parentheticals, `Author et al. (year)` | **Critical** |
| Abbreviations | All-caps tokens of two or more letters (`DNA`, `MRI`, `AI`) | Warning |
| Hedges | `may`, `might`, `could`, `possibly`, `likely`, `suggest(s)`, `appear(s)`, `seem(s)`, `potential(ly)`, `probably`, `perhaps`, `approximately`, `about`, `tend(s)` | Warning |
| Negation | `not`, `no`, `never`, `none`, `neither`, `nor`, `without`, `cannot`, `n't` | Warning |

Counts matter. Changing `45%` to `45–50%` removes one number and adds two, even
if the intended meaning is compatible; the diff reports both sides.

## Exit codes

- `0` — no critical or warning changes (or only warnings, which do not block).
- `2` — at least one number or citation changed.
- `1` — input or runtime error.

Warnings do not change the exit code, but they are printed and written to
`fact_check.json`. Always review them.

## What the checker does not cover

- Spelled-out numbers (`twelve` → `sixteen`).
- Units written as separate words that are not in the optional unit list.
- Numeric values inside tables, figures, equations, or supplementary files.
- Citation styles not matched by the three regex patterns.
- Reference-list entries (only in-text citation tokens are compared).
- Hyphenation, Unicode lookalikes, or escaped markup edge cases.
- Semantic changes that preserve the same tokens, such as reordering
  “A was greater than B” to “B was greater than A.”
- Claims rephrased with the same hedges but a different strength.
- Deletions of whole sentences that contain no numbers or citations.

For these reasons, fact preservation always requires human review. The checker
is useful for catching the most common accidental edit, not for certifying that
a revision is scientifically identical.

## Recommended revision protocol

1. Copy the original paragraph to a scratch file.
2. Apply one suggestion at a time.
3. Diff the paragraph text and run `verify_revision.py` for the paragraph (or the
   whole document).
4. If `critical=yes`, inspect `fact_check.md`:
   - Was a number intentionally corrected? Then update the claim and record why.
   - Was it accidental? Revert.
5. If `warning=yes`, read the changed hedge/negation/abbreviation in context.
   A hedge removed by a paraphrase can change the strength of a claim.
6. Only then append the edit with `record_revision.py`.

## Revision log fields

Each `review-record` entry includes:

- `schema`, `created_utc`
- `suggestion_id`, `paragraph_id`
- `original_sha256`, `revised_sha256`
- `original_word_count`, `revised_word_count`
- `note`
- `status: "applied"`, `applied: true`
- `fact_check`: `critical`, `warning`, and per-category removed/added tokens

Initial review entries use `status: "proposed"` and include the suggestion text,
feature, evidence, priority, and paragraph hash. The log is JSONL so it can be
appended without rewriting earlier records.

## Limitations statement to reuse

> The fact check compares detected numbers, citations, abbreviations, hedges,
> and negation tokens. It does not check tables, figures, equations, or meaning.
> A passing result means those tokens were preserved, not that the revision is
> semantically identical.
