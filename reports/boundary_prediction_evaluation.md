# Boundary Prediction Evaluation

## Method

Boundary label `0` means Page B continues Page A's visit. Label `1` means Page B begins a new visit. The project evaluates three predictors and a fixed majority ensemble:

- **XGBoost:** numeric visible-text features; 50 estimators, depth 2, learning rate 0.05, CPU histogram training, threshold 0.5.
- **Fine-tuned Cross-Encoder:** `cross-encoder/ms-marco-MiniLM-L-6-v2`, CPU, maximum length 512, two epochs, batch size 4, learning rate 1e-5.
- **OpenAI baseline:** zero-shot Responses API request with strict structured output. Historical evaluation used `gpt-4o-mini`.
- **Majority ensemble:** fixed binary combination of aligned available model predictions.

The current OpenAI source reads `OPENAI_MODEL` from the project environment and defaults to `gpt-5.6-luna`. That configuration is not a rerun of the historical `gpt-4o-mini` results. The GPT-5.6 Luna one-pair smoke test was only a configuration check.

## Held-out Stage 9 results

The test split contains four synthetic PDFs and 30 pairs. Ground-truth labels were used only after prediction for evaluation.

| Model | Precision | Recall | F1 | F1 ±1 | Pk | WindowDiff | Pairwise F1 | ARI | Visit exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | 0.733333 | 0.785714 | 0.758621 | 0.758621 | 0.375000 | 0.375000 | 0.630556 | 0.553461 | 0.500000 |
| Cross-Encoder | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 | 1.000000 |
| OpenAI `gpt-4o-mini` | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 | 1.000000 |
| Majority ensemble | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 | 1.000000 |

The perfect test results are not evidence of real-world generalization because the held-out sample contains only four synthetic PDFs.

## Train and validation classification context

| Model | Train F1 | Validation F1 | Train ROC-AUC | Validation ROC-AUC |
|---|---:|---:|---:|---:|
| XGBoost | 0.838710 | 0.900000 | 0.930767 | 0.964286 |
| Cross-Encoder | 0.971429 | 0.947368 | 1.000000 | 1.000000 |
| Historical OpenAI baseline | 1.000000 | 1.000000 | N/A | N/A |

The OpenAI ROC-AUC values are N/A because all self-reported confidence scores were identical. A constant confidence cannot provide a discriminative ranking, so `0.5` is not substituted.

## Segmentation metric definitions

Visit ranges are reconstructed independently within each document. Metrics include exact boundary F1, one-to-one boundary F1 within ±1 page, Pk, WindowDiff, pairwise F1, ARI, and exact visit-range accuracy. Boundary counts are micro-aggregated; sequence metrics are macro-averaged over documents with defined values; exact visit accuracy pools exact range matches. Undefined metrics remain N/A.

## Verified OpenAI usage

Historical train/validation usage was 185,648 total tokens with average latencies of 2.393060 seconds for training and 2.265026 seconds for validation; total inference duration was 430.103836 seconds. Stage 9 test usage was 35,704 tokens, 70.725698 seconds total, and 2.357523 seconds average latency across 30 pairs. Cost was not calculated because verified pricing was not embedded in the reports.

## Limitations

The test set is small and synthetic. The current GPT-5.6 Luna configuration has not replaced or overwritten the historical evaluation. No claim is made that the best synthetic score will generalize to real medical records.
