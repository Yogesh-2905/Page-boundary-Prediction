# Capstone 3: Medical Visit Boundary Prediction and AI Validation

Capstone 3 reconstructs medical visits from ordered PDF pages. It predicts whether the second page in each consecutive pair continues the current visit or starts a new one, converts those predictions into visit page ranges, evaluates segmentation quality, and applies a separate AI validation layer to identify cases for human review.

The dataset is synthetic and the application is a research/demo workflow, not a clinical decision-support system.

## Problem statement

Given consecutive pages A and B from a medical-record PDF, predict whether Page B begins a new visit.

| Label | Meaning |
|---:|---|
| `0` | Same visit continues from Page A to Page B. |
| `1` | Page B starts a new visit. |

The model boundary decisions are reconstructed into complete visits such as `pages 1-3`, `pages 4-7`, and `pages 8-10`.

## Key objectives

- Build a document-level, leakage-aware page-pair pipeline.
- Compare XGBoost, a fine-tuned Cross-Encoder, and an OpenAI zero-shot baseline.
- Evaluate boundary predictions and reconstructed visits on an untouched test split.
- Add explainable rule checks, model-agreement evidence, and a local Qwen3:4b validator.
- Separate human-AI agreement from independent human assessment of whether a genuine issue exists.
- Provide aggregate monitoring infrastructure and a Streamlit demonstration application.

## Architecture

```mermaid
flowchart TD
    A["Medical PDF"] --> B["Extract Text from Each Page"]
    B --> C["Create Consecutive Page Pairs"]
    C --> D["Feature Engineering"]

    D --> E1["XGBoost Model"]
    D --> E2["Fine-Tuned Cross-Encoder"]
    D --> E3["OpenAI LLM Baseline"]

    E1 --> F["Combine Available Model Predictions"]
    E2 --> F
    E3 --> F

    F --> G["Boundary Decisions"]
    G --> H["Reconstruct Medical Visits"]
    H --> I["Predicted Visit Page Ranges"]

    I --> J["Segmentation Evaluation"]
    GT["Ground Truth Labels"] --> J

    I --> K["AI Validation Layer"]
    F --> K
    K --> L["Rule Checks and Model Agreement"]
    L --> M["Local Qwen3:4b Validator"]
    M --> N["PASS / REVIEW_REQUIRED / INCONCLUSIVE"]
    N --> O["Human Review"]
    O --> P["Independent Issue Assessment"]
    P --> Q["Validator Evaluation"]

    Q --> R["Aggregate Monitoring"]
    H --> S["Streamlit Application"]
    N --> S
    R --> S
```

Ground truth is used for supervised training and offline evaluation only. It is never supplied as input to live PDF boundary prediction or to the AI judge. The validation layer assesses reconstructed visits and does not silently change their predicted boundaries.

## Dataset and document-level splits

The audited synthetic dataset contains 30 PDFs, 241 pages, 122 visits, and 211 consecutive page pairs.

| Split | Documents | Pairs | Positive boundaries | Continuations |
|---|---:|---:|---:|---:|
| Train | 22 | 157 | 68 | 89 |
| Validation | 4 | 24 | 10 | 14 |
| Test | 4 | 30 | 14 | 16 |
| **Total** | **30** | **211** | **92** | **119** |

Splitting is document-level: the four test documents were held out from model development. Private PDFs, extracted page text, ground truth, split files, and other local data are excluded from the public repository by `.gitignore`.

Detailed preparation evidence is in [dataset and preprocessing](reports/dataset_and_preprocessing.md).

## Boundary prediction methodology

### Visible-text features

The feature pipeline uses adjacent page text and computes date change, provider change, printed-page-number reset, header change, and embedding similarity. The embedding model is the locally cached `sentence-transformers/all-MiniLM-L6-v2` model with 384-dimensional embeddings. Date or provider changes are signals, not automatic boundary labels.

### Models

| Model | Role | Configuration |
|---|---|---|
| XGBoost | Supervised tabular baseline | 50 estimators, depth 2, learning rate 0.05, CPU histogram training, threshold 0.5. |
| Fine-tuned Cross-Encoder | Text-pair classifier | `cross-encoder/ms-marco-MiniLM-L-6-v2`, CPU, max length 512, two epochs, batch size 4, learning rate 1e-5. |
| OpenAI baseline | Zero-shot text classifier | Responses API with strict structured JSON output. Historical evaluation used `gpt-4o-mini`. |
| Available-model ensemble | Fixed binary combination | Uses aligned available model predictions; unresolved cases are not fabricated as class 0. |

The current OpenAI integration reads its model from environment configuration and defaults to `gpt-5.6-luna`. This current configuration is distinct from the historical Stage 9 `gpt-4o-mini` evaluation. A one-pair GPT-5.6 Luna smoke test is a configuration check, not a full evaluation.

## Visit reconstruction

Pairs are ordered independently within each document. The first page begins the first visit. A boundary of 1 on `(Page A, Page B)` closes the current visit at Page A and starts a new visit at Page B. A boundary of 0 extends the current visit.

The reusable implementation is [`src/evaluation/visit_reconstruction.py`](src/evaluation/visit_reconstruction.py). Segmentation metrics are implemented in [`src/evaluation/segmentation_metrics.py`](src/evaluation/segmentation_metrics.py): exact boundary F1, one-to-one boundary F1 within one page, Pk, WindowDiff, pairwise F1, ARI, and exact visit-range accuracy. Documents are evaluated independently; they are never concatenated.

## AI validation workflow

The validator complements boundary models rather than replacing them.

1. Rule checks identify missing/short text, page gaps, unusual visit lengths, missing structure, and suspicious date/provider patterns.
2. Model-agreement logic records unanimous predictions and disagreements among available boundary models.
3. Relevant sanitized visit and adjacent-page evidence is sent to local Ollama `qwen3:4b`.
4. The structured judge returns:
   - `PASS`: evidence is coherent and no concrete material concern is found.
   - `REVIEW_REQUIRED`: concrete evidence suggests a possible merge, structural inconsistency, or other material issue.
   - `VALIDATION_INCONCLUSIVE`: evidence is unusable, the response is invalid, or the local service fails.

Repeated synthetic sections, provider changes, date changes, and model disagreement are review signals only. They are not proof of an error by themselves. Failed judge calls remain inconclusive and are never silently converted to PASS.

## Human review and independent issue assessment

The first human workbook measured agreement with the AI decision using `JUSTIFIED`, `NOT_JUSTIFIED`, and `UNCERTAIN`. That is human-AI agreement, not an independent issue label.

The independent assessment asked whether a genuine issue was present:

| Assessment | Count |
|---|---:|
| `NO_ISSUE` | 15 |
| `UNCERTAIN` | 3 |
| `ISSUE_PRESENT` | 0 |

Because no positive issue cases were independently confirmed, genuine-issue recall and error catch rate cannot be measured. `N/A` means unavailable or unassessable; it does not mean zero.

## Evaluation results and target comparison

### Stage 9 held-out boundary evaluation

The following are the authoritative test results from the four synthetic held-out PDFs:

| Model | Boundary precision | Boundary recall | Boundary F1 | F1 ±1 | Pk | WindowDiff | Pairwise F1 | ARI | Visit exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | 0.733333 | 0.785714 | 0.758621 | 0.758621 | 0.375000 | 0.375000 | 0.630556 | 0.553461 | 0.500000 |
| Cross-Encoder | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 | 1.000000 |
| Historical OpenAI `gpt-4o-mini` | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 | 1.000000 |
| Majority ensemble | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 0.000000 | 1.000000 | 1.000000 | 1.000000 |

The test set contains only four synthetic PDFs, so perfect scores do not establish real-world generalization. Historical OpenAI train/validation classification F1 was 1.0, but ROC-AUC is **N/A** because all self-reported confidence scores were constant and therefore provided no ranking variation.

### Validator comparison and targets

For the original validator, the 15 eligible Stage 12B records produced TP=0, FP=8, TN=7, FN=0. The false flag rate was `8/(8+7)=0.533333`; diagnostic precision was `0/(0+8)=0`; accuracy was `7/15=0.466667`; and Cohen's kappa was `0.000000` with a severe one-class limitation. Error catch rate and diagnostic recall were N/A because there were zero confirmed positive cases.

Stage 15 changed the decision distribution from Stage 10B's 11 review flags and 7 passes to 0 review flags, 17 passes, and 1 safe inconclusive result. Seven of the eight original false positives became PASS. This was run on the same 18 cases that informed the improvement, so it is not an independent evaluation.

The original project targets—error catch rate at least 0.85, false flag rate at most 0.10, Cohen's kappa at least 0.70, and monitoring error within 3 percentage points—are not all achieved or assessable. The false flag target was not met in Stage 12B; positive-case targets and longitudinal monitoring remain unassessable.

See [boundary prediction evaluation](reports/boundary_prediction_evaluation.md) and [AI validation evaluation](reports/ai_validation_evaluation.md).

## Monitoring framework

[`src/monitoring/monitor_store.py`](src/monitoring/monitor_store.py) provides an append-only SQLite store independent of Streamlit. It records run identifiers, timestamps, run type, document/visit counts, model and validator versions, aggregate prediction counts, agreement/disagreement counts, validator distributions, latency, token totals, and separate human-feedback aggregates.

Raw medical text, PDFs, patient identifiers, credentials, and API keys are rejected or excluded. Boundary performance, validator diagnostics, and human-AI agreement remain separate metric categories. Monitoring error cannot be established from one review period; repeated independently reviewed batches are required.

See [monitoring framework](reports/monitoring_framework.md).

## Streamlit application

The current [`app.py`](app.py) provides Project Overview, Synthetic Evaluation, New PDF Processing, and Boundary Prediction Results. It uses the existing extraction, model, reconstruction, validation, and monitoring modules rather than duplicating model logic.

For an uploaded PDF, the application extracts page text, runs available local boundary models, optionally runs OpenAI when configured, combines available predictions safely, reconstructs visits, and invokes local Qwen validation when Ollama is available. OpenAI is optional; its absence does not block local models or Qwen validation. Live extracted text is not written to the aggregate monitoring store.

## Installation and execution

Use the project-local environment:

```powershell
cd "<project-root>"
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
& ".\.venv\Scripts\python.exe" -m streamlit run app.py
```

The checked-in [`.env.example`](.env.example) contains placeholders only. Copy it to a local `.env` and configure credentials privately when the optional OpenAI path is authorized. Never publish `.env`.

## Project structure

```text
Capstone_3/
├── app.py
├── README.md
├── .env.example
├── .gitignore
├── requirements.txt
├── src/                    # extraction, features, models, evaluation, validation, monitoring
├── scripts/                # training, extraction and evaluation entry points
├── tests/                  # automated tests
├── reports/                # five consolidated public reports
├── artifacts/              # local models, predictions and aggregate evaluation state
└── data/                   # local/private PDFs, labels, text and split data
```

The public repository excludes `.env`, private PDFs, ground truth, local extracted data, generated predictions, workbooks, local monitoring state, and other sensitive artifacts through `.gitignore` and release policy. The removed development-only directories `app/`, `docs/`, and `experiments/` are not part of the current tree.

## Limitations and future improvements

- The held-out evaluation contains only four synthetic PDFs and 30 page pairs.
- The independent issue sample contains no `ISSUE_PRESENT` cases, so issue-catching recall cannot be measured.
- Stage 15 is a same-case diagnostic comparison informed by Stage 13, not independent validation.
- The validator is a review aid, not a clinical safety guarantee.
- Longitudinal monitoring error requires repeated independently reviewed batches and remains unverified.
- OpenAI availability, model access, pricing, and credentials are environment-dependent.
- Future work should add a larger independently labeled dataset with positive and negative issue cases, multiple reviewers, and a preregistered validator evaluation.

## Consolidated technical reports

- [Dataset and preprocessing](reports/dataset_and_preprocessing.md)
- [Boundary prediction evaluation](reports/boundary_prediction_evaluation.md)
- [AI validation evaluation](reports/ai_validation_evaluation.md)
- [Validator improvement](reports/validator_improvement.md)
- [Monitoring framework](reports/monitoring_framework.md)
