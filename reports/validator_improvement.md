# Validator Improvement and Diagnostic Comparison

## False-positive findings

Stage 13 investigated exactly eight Stage 10B records with `REVIEW_REQUIRED` and independent `NO_ISSUE`. The most frequent observed contributing cause was repeated synthetic template content: 7 of 8 cases. Other overlapping categories were model-disagreement overreaction (2), provider/date variation (2), ambiguous-evidence overreaction (3), and one false possible-merge case. These categories overlap and are not additive.

The analysis found that repeated headings, adjacent provider/date differences, and model disagreement were sometimes treated as stronger evidence than the internally coherent encounter context. These observations motivated, but did not themselves validate, the next prompt revision.

## Stage 14 changes

The isolated Stage 14 implementation retained local Ollama `qwen3:4b` and changed the decision criteria:

- repetition alone is not a structural error;
- provider/date variation requires a concrete contradiction or visit-integrity consequence;
- disagreement is a review signal, not proof of a bad boundary;
- `REVIEW_REQUIRED` requires concrete supporting evidence;
- insufficient or unusable evidence remains `VALIDATION_INCONCLUSIVE`.

Stage 10B source and results were preserved.

## Stage 15 same-case comparison

Stage 15 used the same 18 visits and evidence that informed the improvement. It is diagnostic, not independent validation.

| Decision | Stage 10B | Stage 14 |
|---|---:|---:|
| REVIEW_REQUIRED | 11 | 0 |
| PASS | 7 | 17 |
| VALIDATION_INCONCLUSIVE | 0 | 1 |

Eleven decisions changed: ten original review flags became PASS and one became a safe inconclusive timeout. Seven of the eight original false positives became PASS. Among the 15 `NO_ISSUE` cases, the valid-binary Stage 14 false flag rate was `0/(0+14)=0.000000`, with binary coverage 14/15.

Stage 15 recorded 17 valid structured responses, one safe timeout, 36,701 total tokens, 1,099.300 seconds total duration, and 64.665 seconds average valid-response latency.

## Interpretation and limitations

The lower review-flag rate is consistent with the intended prompt changes, but it cannot establish independent generalization, genuine-issue recall, or error catch rate. There were still zero confirmed `ISSUE_PRESENT` cases, and the same reviewed cases informed the improvement. A larger independently labeled sample with positive and negative issue cases is required.
