# AI Validation Evaluation

## Validation design

The AI validation layer examines reconstructed visits after boundary prediction. It does not modify boundaries and does not receive ground-truth labels, hidden visit ranges, patient identity fields, or other hidden metadata.

The pipeline combines:

1. Explainable rule checks for empty/short text, gaps, unusual lengths, missing structure, and suspicious date/provider patterns.
2. Model-agreement evidence from available boundary predictors.
3. Sanitized visit text, adjacent context, and relevant disagreement evidence for local Ollama `qwen3:4b`.

`PASS` indicates sufficient coherent evidence without a concrete material concern. `REVIEW_REQUIRED` indicates concrete evidence requiring human inspection. `VALIDATION_INCONCLUSIVE` is reserved for missing/unusable evidence, malformed responses, timeouts, or service failures.

Repeated synthetic sections, provider changes, date changes, and model disagreement are signals only; none is proof of a segmentation error by itself.

## Original Stage 10B execution

| Measure | Result |
|---|---:|
| Visits | 18 |
| PASS | 7 |
| REVIEW_REQUIRED | 11 |
| VALIDATION_INCONCLUSIVE | 0 |
| Successful structured responses | 18 |
| Model agreements | 23 |
| Model disagreements | 7 |
| Total latency | 1,218.292 seconds |
| Average latency | 67.683 seconds |
| Total tokens | 36,801 |

## Human review distinction

Stage 11 measured agreement with the AI decision using `JUSTIFIED`, `NOT_JUSTIFIED`, and `UNCERTAIN`. Those labels are not independent issue truth and must not be used as diagnostic TP/FP/TN/FN references.

Stage 12B independently assessed genuine issue presence:

| Independent label | Count |
|---|---:|
| `NO_ISSUE` | 15 |
| `UNCERTAIN` | 3 |
| `ISSUE_PRESENT` | 0 |

Among the 15 eligible records, the original validator had TP=0, FP=8, TN=7, FN=0. The false flag rate was `8/(8+7)=0.533333`; diagnostic precision was `0/(0+8)=0`; accuracy was `7/15=0.466667`; and Cohen's kappa was `0.000000`, with a severe one-class limitation.

Error catch rate and diagnostic recall are **N/A**, not zero, because `TP+FN=0`: no independently confirmed positive issue cases existed. The validator's ability to catch genuine issues therefore remains unassessed.

## Target comparison

| Target | Result |
|---|---|
| Error catch rate >= 0.85 | N/A; no positive cases. |
| False flag rate <= 0.10 | Not met in Stage 12B; observed 0.533333. |
| Cohen's kappa >= 0.70 | Not established; one-class reference makes the observed value uninformative for issue detection. |

The sample is one small review period and cannot establish monitoring error or longitudinal validator performance.
