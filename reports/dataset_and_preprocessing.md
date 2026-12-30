# Dataset and Preprocessing

## Scope

This report consolidates the verified dataset audit, PDF extraction, split construction, and feature-engineering evidence. The source data is synthetic medical-record content and remains local/private.

## Dataset summary

| Quantity | Count |
|---|---:|
| PDFs | 30 |
| Pages | 241 |
| Visits | 122 |
| Consecutive page pairs | 211 |
| Positive boundaries | 92 |
| Continuations | 119 |

Visit lengths are 1 page: 49 visits, 2 pages: 27 visits, and 3 pages: 46 visits. PDFs contain 5-10 pages, with an average of 8.03 pages.

## Document-level splits

| Split | Documents | Pairs | Positive | Negative |
|---|---:|---:|---:|---:|
| Train | 22 | 157 | 68 | 89 |
| Validation | 4 | 24 | 10 | 14 |
| Test | 4 | 30 | 14 | 16 |

The split is document-level and follows source document order. Each document appears in exactly one split; pairs are consecutive, complete, unique, and non-overlapping. The test split was held out for final Stage 9 evaluation.

## Extraction

All 241 pages were extracted successfully. No page required OCR review and no extraction failures were reported. The reusable extractor is [`src/data_extraction/pdf_text_extractor.py`](../src/data_extraction/pdf_text_extractor.py), and page records are written as JSONL for downstream processing.

## Feature engineering

Features use visible text from adjacent pages:

| Feature | Definition |
|---|---|
| `date_change` | Two explicit dates are present and differ. |
| `provider_change` | Explicit provider context differs. |
| `page_number_reset` | Printed Page B numbering resets to 1 from another number. |
| `header_change` | Department/title-like headers differ according to a heuristic similarity rule. |
| `embedding_similarity` | Cosine similarity from local `all-MiniLM-L6-v2` embeddings, 384 dimensions. |

Date and provider coverage was 122/241 pages; header coverage was 241/241 pages. Missing dates/providers are handled conservatively. Feature generation does not use actual boundary labels or hidden visit metadata as inputs.

## Privacy and leakage controls

Patient identity, MRN, DOB, sex, encounter ID, visit number, visit ranges, and total visit counts are excluded from model inputs. Ground truth is retained for training targets and offline evaluation only. Live PDF processing does not load ground truth.

Raw PDFs, extracted text, labels, split files, and private mappings are excluded from public release. The repository `.gitignore` protects the local data directories; a public release should also verify that none of these files are already tracked.

## Reproducibility

The feature and extraction implementations remain in `src/`, with command-line entry points under `scripts/`. The source datasets and generated data are intentionally not included in the public repository.
