# GitHub Cleanup and OpenAI Model Reference Audit

**Scope:** read-only inventory of the current Capstone 3 workspace. No files were moved, deleted, staged, committed, or sent to an API.

## Executive summary

- Before this audit report was created, the workspace contained **123 files** when .venv and Python cache directories are excluded; the current workspace contains 124 files including this report.
- The pre-report measured workspace size was **93,654,473 bytes (89.30 MiB)**; the current measured size is **93,671,191 bytes (89.31 MiB)**.
- The current source-only public package—application, source, scripts, tests, README, five consolidated reports, this audit report, requirements, Git configuration, and .env.example—is **52 files / 332,958 bytes (0.32 MiB)**.
- Including local model bundles raises that current package to **61 files / 91,950,638 bytes (87.69 MiB)**, dominated by the Cross-Encoder model.safetensors file.
- The current .gitignore protects most private/generated content, but it does **not** exclude artifacts/validation/; add that directory to the proposed public ignore policy unless its aggregate JSON is explicitly reviewed.
- No Git repository is initialized, so tracked/untracked status cannot yet be assessed.

## 1. Size inventory

### Major directories

| Directory | Files | Size | Classification |
|---|---:|---:|---|
| artifacts/ | 30 | 92,138,483 bytes | Models, predictions, evaluation, review and monitoring state |
| data/ | 40 | 1,199,478 bytes | Private PDFs, labels, splits and extracted/engineered data |
| src/ | 18 | 120,461 bytes | Runtime and evaluation source |
| tests/ | 13 | 71,131 bytes | Automated tests |
| scripts/ | 10 | 68,403 bytes | Training, extraction, evaluation and validation entry points |
| root files | 6 | 42,613 bytes | Application, documentation, configuration and secret/template files |
| reports/ | 6 | 29,882 bytes | Five consolidated reports plus this audit report |
| .vscode/ | 1 | 66 bytes | Local editor settings |

.venv/ and Python cache directories were excluded.

### Thirty largest files

| Rank | Path | Size |
|---:|---|---:|
| 1 | artifacts/models/cross_encoder_boundary/model.safetensors | 90,866,412 bytes |
| 2 | artifacts/models/cross_encoder_boundary/tokenizer.json | 711,649 bytes |
| 3 | data/processed/page_text.jsonl | 533,635 bytes |
| 4 | artifacts/evaluation/stage9_test_results.json | 129,245 bytes |
| 5 | artifacts/evaluation/visit_segmentation_results.json | 73,390 bytes |
| 6 | artifacts/reports/stage10b_local_validation_results.json | 50,909 bytes |
| 7 | data/ground_truth/master_ground_truth.json | 49,963 bytes |
| 8 | artifacts/predictions/openai_train_predictions.csv | 41,060 bytes |
| 9 | artifacts/models/xgboost_baseline.json | 32,798 bytes |
| 10 | artifacts/monitoring/monitoring.sqlite | 32,768 bytes |
| 11 | app.py | 27,925 bytes |
| 12 | artifacts/reports/stage11_human_review_workbook.xlsx | 27,106 bytes |
| 13 | artifacts/reports/stage10_local_validation_results.json | 24,305 bytes |
| 14 | data/raw_pdfs/<private-pdf-01>.pdf | 22,094 bytes |
| 15 | data/raw_pdfs/<private-pdf-02>.pdf | 22,079 bytes |
| 16 | data/raw_pdfs/<private-pdf-03>.pdf | 21,624 bytes |
| 17 | data/raw_pdfs/<private-pdf-04>.pdf | 21,299 bytes |
| 18 | data/raw_pdfs/<private-pdf-05>.pdf | 20,785 bytes |
| 19 | data/raw_pdfs/<private-pdf-06>.pdf | 20,351 bytes |
| 20 | data/raw_pdfs/<private-pdf-07>.pdf | 20,264 bytes |
| 21 | data/raw_pdfs/<private-pdf-08>.pdf | 20,096 bytes |
| 22 | data/raw_pdfs/<private-pdf-09>.pdf | 20,032 bytes |
| 23 | data/raw_pdfs/<private-pdf-10>.pdf | 19,996 bytes |
| 24 | data/raw_pdfs/<private-pdf-11>.pdf | 19,901 bytes |
| 25 | data/processed/page_pair_features.csv | 19,810 bytes |
| 26 | data/raw_pdfs/<private-pdf-12>.pdf | 19,571 bytes |
| 27 | data/raw_pdfs/<private-pdf-13>.pdf | 19,340 bytes |
| 28 | data/raw_pdfs/<private-pdf-14>.pdf | 18,912 bytes |
| 29 | data/raw_pdfs/<private-pdf-15>.pdf | 18,883 bytes |
| 30 | data/raw_pdfs/<private-pdf-16>.pdf | 17,379 bytes |

### Artifact inventory

| Area | Files | Size | Recommendation |
|---|---:|---:|---|
| Cross-Encoder bundle | 7 | 91,617,680 bytes | Conditional; required for current offline live workflow |
| XGBoost model | 1 | 32,798 bytes | Conditional; required by app.py live processing |
| Predictions | 12 | 107,814 bytes | Exclude; generated outputs |
| Aggregate evaluation | 3 | 219,463 bytes | Conditional; small but not required for live inference |
| Review artifacts | 5 | 160,758 bytes | Keep local/private |
| Monitoring database | 1 | 32,768 bytes | Exclude; local state |
| Raw PDFs | 30 | 542,658 bytes | Private; never publish |
| Ground truth | 2 | 66,536 bytes | Private; never publish |
| Splits | 3 | 16,735 bytes | Private/generated state |
| Extracted/engineered data | 5 | 573,549 bytes | Private/generated data |

## 2. GitHub publication manifest

### A — KEEP IN GITHUB

Keep the application entry point, all source modules under src/, all scripts under scripts/, all tests under tests/, the root README, the five consolidated reports, this audit report, requirements.txt, .gitignore, and .env.example. These 52 files form the 0.32 MiB source/docs/tests package.

| Set | Purpose |
|---|---|
| app.py | Streamlit entry point |
| README.md, reports/*.md | Public documentation and verified consolidated evidence |
| .gitignore, .env.example, requirements.txt | Safe configuration and dependency contract |
| src/data_extraction/*.py | PDF extraction |
| src/feature_engineering/*.py | Page-pair features and embeddings |
| src/models/*.py | XGBoost, Cross-Encoder and OpenAI boundary code |
| src/evaluation/*.py | Reconstruction and segmentation metrics |
| src/validation/*.py | Rules, agreement and Qwen validation |
| src/monitoring/*.py | SQLite monitoring API |
| scripts/*.py | Reproducible entry points |
| tests/*.py | Automated tests |

### B — EXCLUDE FROM GITHUB, KEEP LOCALLY

| Path or set | Reason |
|---|---|
| .env | Credential-bearing local configuration |
| .venv/ and .vscode/ | Machine/editor state |
| data/raw_pdfs/ | Private medical PDFs and identifying filenames |
| data/ground_truth/ | Sensitive labels and visit annotations |
| data/splits/ | Dataset-specific split state |
| data/processed/ | Extracted medical text, features and split features |
| artifacts/predictions/ | Generated outputs |
| artifacts/reports/*.xlsx and artifacts/reports/stage*.json | Human review and generated validation state |
| artifacts/monitoring/monitoring.sqlite | Local monitoring history |
| caches, bytecode, temporary files and external cleanup backups | Generated or rollback-only content |

### C — CONDITIONAL

| Path | Purpose | Can current app run without it? |
|---|---|---|
| artifacts/models/xgboost_baseline.json | XGBoost weights | No, not for XGBoost live processing |
| artifacts/models/cross_encoder_boundary/ | Local Cross-Encoder bundle | No, not for Cross-Encoder live processing |
| artifacts/evaluation/stage9_test_results.json | Aggregate held-out evidence | Yes for live processing |
| artifacts/evaluation/visit_segmentation_results.json | Aggregate segmentation evidence | Yes for live processing |
| artifacts/validation/stage10_validation_results.json | Historical generated state | Yes; exclude by default |

The current Cross-Encoder loader uses local_files_only=True and app.py passes the local bundle path. A source-only clone can start Streamlit but cannot provide the complete live two-model workflow without separately provisioning these model artifacts.

## 3. Application dependency verification

The live path is:

1. app.py validates the upload and calls src.data_extraction.pdf_text_extractor.extract_documents().
2. The extractor uses PyMuPDF via pymupdf, with fitz fallback.
3. _run_boundary_models() calls page-pair feature generation, the local embedding model, artifacts/models/xgboost_baseline.json, and artifacts/models/cross_encoder_boundary/.
4. _run_openai() calls build_pair_examples(), create_client(), predict_examples(), and prediction_rows() from src/models/openai_boundary_baseline.py only when a key is available.
5. _compare_available_models() checks aligned models; _majority_rows() refuses fewer than two models and leaves two-model disagreements unresolved.
6. src/evaluation/visit_reconstruction.py reconstructs visits.
7. src/validation/rule_validator.py and src/validation/llm_judge_stage14.py provide validation.
8. _record_live_run() writes aggregate metadata through src/monitoring/monitor_store.py; raw text is not persisted.

Known issue: app.py still looks for reports/xgboost_baseline_report.md, reports/cross_encoder_report.md, and reports/openai_baseline_report.md. Those files do not exist after report consolidation, so the classification-metrics subsection is currently empty. This audit does not change the code.

## 4. GPT-4o-mini and GPT-5.6 Luna audit

### Current configuration

| File | Purpose | Classification |
|---|---|---|
| .env | OPENAI_MODEL=gpt-5.6-luna | Current local configuration; never publish |
| .env.example | OPENAI_MODEL=gpt-5.6-luna | Safe public template |
| src/models/openai_boundary_baseline.py | Explicit root .env load with override=True; default gpt-5.6-luna | Current application configuration |
| app.py | Availability-display fallback gpt-5.6-luna | Current application configuration |
| tests/test_app.py | Expected current model | Test fixture |
| README.md and reports/boundary_prediction_evaluation.md | Current-versus-historical explanation | Documentation |

### Historical GPT-4o-mini references

| File | Purpose | Classification |
|---|---|---|
| artifacts/evaluation/stage9_test_results.json | Stored Stage 9 model attribution | Historical result; preserve unchanged |
| artifacts/evaluation/visit_segmentation_results.json | Stored segmentation attribution | Historical result; preserve unchanged |
| src/evaluation/stage9_evaluation.py | Historical MODEL_LABELS mapping | Historical evaluation code, not live client |
| scripts/evaluate_stage9.py | Held-out Stage 9 runner | Historical evaluator, not app runtime |
| scripts/evaluate_visit_segmentation.py | Historical segmentation runner | Historical evaluator, not app runtime |
| app.py | Historical dashboard label/old report lookup | Compatibility reference; currently stale |
| README.md and reports/boundary_prediction_evaluation.md | Historical result tables | Documentation; correctly labeled |

No outdated GPT-4o-mini default was found in active OpenAI client configuration. Do not replace these historical strings blindly.

## 5. Proposed .gitignore additions

The current .gitignore already protects .env, .venv, caches, raw PDFs, ground truth, splits, extracted text, predictions, monitoring, workbooks and model artifacts. Add:

    artifacts/validation/

Optionally exclude aggregate evaluation JSON unless explicitly approved:

    artifacts/evaluation/

If aggregate JSON is published, use explicit allow-list exceptions. Retain !.env.example.

## 6. Complete file classification

The current measured scope contains 124 files. All public source, script, test and report files are KEEP as listed in section 2. The remaining files are classified below; private PDF filenames are intentionally not reproduced.

| Current path or complete glob | Count | Action | Dependency/risk |
|---|---:|---|---|
| .env | 1 | PRIVATE | Secret; never publish |
| .env.example, .gitignore, requirements.txt | 3 | KEEP | Safe public configuration |
| .vscode/settings.json | 1 | PRIVATE | Local editor state |
| app.py | 1 | KEEP | Required application entry point |
| src/**/*.py | 18 | KEEP | Runtime/evaluation source |
| scripts/**/*.py | 10 | KEEP | Required/reproducible entry points |
| tests/**/*.py | 13 | KEEP | Required verification |
| reports/*.md | 5 | KEEP | Consolidated public reports |
| reports/github_cleanup_and_model_audit.md | 1 | KEEP | This read-only publication audit |
| artifacts/models/xgboost_baseline.json | 1 | CONDITIONAL | Required by live app |
| artifacts/models/cross_encoder_boundary/* | 8 | CONDITIONAL | Required by local Cross-Encoder; 90.9 MB bundle |
| artifacts/evaluation/*.json | 2 | CONDITIONAL | Small aggregate historical evidence |
| artifacts/validation/stage10_validation_results.json | 1 | PRIVATE | Generated validation state; currently missed by ignore rules |
| artifacts/predictions/*.csv | 12 | PRIVATE | Generated predictions |
| artifacts/reports/stage10_local_validation_results.json | 1 | PRIVATE | Historical local validation output |
| artifacts/reports/stage10b_local_validation_results.json | 1 | PRIVATE | Local validator output |
| artifacts/reports/stage11_human_review_workbook.xlsx | 1 | PRIVATE | Human review content |
| artifacts/reports/stage12b_independent_issue_assessment.xlsx | 1 | PRIVATE | Independent issue assessment |
| artifacts/reports/stage15_validation_results.json | 1 | PRIVATE | Same-case comparison output |
| artifacts/monitoring/monitoring.sqlite | 1 | PRIVATE | Local monitoring state |
| data/raw_pdfs/*.pdf | 30 | PRIVATE | Medical documents and identifying filenames |
| data/ground_truth/* | 2 | PRIVATE | Labels and visit metadata |
| data/splits/* | 3 | PRIVATE | Dataset split state |
| data/processed/page_text.jsonl | 1 | PRIVATE | Extracted medical text |
| data/processed/page_pair_features.csv | 1 | PRIVATE | Generated features |
| data/processed/splits/* | 3 | PRIVATE | Generated split features |

This table accounts for every current file by exact file or complete glob/count; the only suppressed literals are private PDF filenames.

## 7. Security and publication risks

- .env exists locally and was not printed, hashed or copied. .env.example contains placeholders only.
- No credential-shaped sk-, AIza, bearer-token, private-key, or long API-key assignment was found in the proposed public source/document set.
- Raw PDFs, ground truth, extracted text, splits, predictions, workbooks and monitoring state are excluded from the proposed public package.
- No private absolute Windows project path was found in the proposed public source/document set.
- .git is absent; tracked/untracked status cannot be assessed until Git is initialized. Do not initialize or publish before applying the manifest.
- The external cleanup archive must remain outside the repository.

## 8. Recommended implementation order after approval

1. Add artifacts/validation/ to .gitignore and decide whether aggregate evaluation JSON is public.
2. Keep .env local; publish only .env.example.
3. Decide whether the model bundles are in GitHub, release assets, or a documented provisioning channel.
4. Fix the three stale report paths in app.py and coordinate any training-script path changes.
5. Review aggregate JSON for privacy before any allow-list exception.
6. Initialize Git only after exclusions are applied; inspect the candidate list before staging.
7. Run imports, focused tests and Streamlit startup checks after approved path changes. Do not rerun inference or APIs.

## 9. Expected public sizes

| Policy | Files | Size |
|---|---:|---:|
| Source/docs/tests and this audit report | 52 | 332,958 bytes / 0.32 MiB |
| Plus two aggregate evaluation JSON files | 54 | 535,593 bytes / 0.51 MiB |
| Plus all local model artifacts | 61 | 91,950,638 bytes / 87.69 MiB |

These are measured filesystem sizes, excluding .venv and caches, not compressed Git object sizes and not a claim that files are currently tracked.

## Conclusion

The safest public baseline is the source-only package plus five consolidated reports and the safe configuration template. The active OpenAI integration correctly defaults to GPT-5.6 Luna without relabeling historical GPT-4o-mini evidence. The unresolved decisions are model-bundle distribution and the stale consolidated-report paths in app.py and training scripts. Both should be addressed before the first public commit.
