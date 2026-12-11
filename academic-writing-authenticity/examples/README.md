# Example Data

- `paper.md` — a short synthetic manuscript used to demonstrate section-aware
  paragraph review. It intentionally contains one unusually long sentence and a
  repeated phrase across methods paragraphs.
- `profile.json` — a v0.4+ stylometry profile built from three synthetic example
  papers in the analyzer repository. It illustrates the profile schema and is
  **not** a profile of a real author.

Run:

```bash
python scripts/review_paper.py \
  --paper examples/paper.md \
  --profile examples/profile.json \
  --output-dir /tmp/academic-review-demo
```

The demo should report approximately 10 paragraphs across 5 sections and a
mixture of high/medium priority suggestions. Counts may vary with spaCy version
because sentence and dependency features are model-dependent.
