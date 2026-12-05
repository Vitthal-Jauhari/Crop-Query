# CropQuery

CropQuery is a research prototype that connects crop-leaf image classification to retrieval-augmented generation (RAG) and multilingual translation across 11 Indian languages. The mobile frontend is [CropQuery-Mobile](https://github.com/Vitthal-Jauhari/CropQuery-Mobile).

## Pipeline Overview

- **Vision ensemble (`src/vision.py`):** Averages softmax probabilities from ResNet50, EfficientNet-B3, and DenseNet121 across 64 crop–condition classes (`224×224` input). When top probability is below `80%`, it queries a `k=7` FAISS index over concatenated `4,608`-d features to report similarity (`FAISS_DISABLE_OVERRIDE = True`; the ensemble label is not replaced). In the batch pipeline (`src/pipeline.py`), `Healthy` predictions at `>= 80%` short-circuit downstream stages.
- **Knowledge retrieval (`src/retriever.py`, `src/knowledge_base.py`):** Embeds the predicted class and English-translated query with `all-MiniLM-L6-v2` against ChromaDB (`178,854` documents: `39` curated local crop–condition sheets + `178,815` non-empty Kisan Call Centre Q&A pairs from Hugging Face revision `57535f94`). Local entries match crop+condition, then crop-only, then unfiltered; Kisan chunks are stored with `crop="general"` and truncated at `1,500` characters on ingest.
- **Two-stage advisor (`src/advisor.py`):** Quantized 4-bit LLaVA-Next (`llava-v1.6-mistral-7b-hf`) runs greedy Step 1 (visual description + affected-area check) followed by Step 2 (English advisory synthesis with optional weather/location context and intent section routing). A keyword rule appends a safety caution when a pest condition coincides with fungicide keywords.
- **Translation (`src/translator.py`):** Uses `deep-translator` (`GoogleTranslator`) for query translation to English and output translation into `11` non-English Indian languages (`Hindi`, `Tamil`, `Telugu`, `Kannada`, `Malayalam`, `Bengali`, `Marathi`, `Gujarati`, `Punjabi`, `Odia`, `Urdu`), with `26`-chemical placeholder masking in `src/pipeline.py`.

## Full-System Evaluation Summary (`notebooks/cropquery-system-eval.ipynb`)

- **Grouped split (`data/split_manifest_v1.csv`, SHA-256 `97414fc5...`):** `132,955` images mapped across 9 public sources ([source inventory](results/source_inventory_v1.json)); `65` conflicting-label images excluded, yielding `106,332` training, `6,635` validation, and `19,923` test images (`16,864` groups; `0` exact 0-bit `dhash` duplicates between test and training). Because the deployed `*_f2_best.pth` weights predated the manifest, classifier-dependent metrics are treated as diagnostic.
- **Retrieval coverage & truncation (`n = 19,923`):** Exact crop+condition sheets cover `22 / 64` classes (`37.0%` of predictions), crop-only covers `31 / 64` (`39.2%`), and `11 / 64` fall back to unfiltered search (`23.8%`). The original `400`-character truncation stripped chemical/treatment keywords in `30.6%` of queries (`0.0%` at `1,500` characters).
- **Difficulty-enriched real-image trace (`n = 151`; `117` diseased, `34` healthy):** `52 / 117` diseased images terminated early (`7` CNN healthy shortcut, `35` Stage-1 false-healthy, `10` Stage-1 non-leaf, including `23 / 67` with correct CNN labels), while `10 / 34` healthy images reached Step 2. Across the `75` Step-2 generations, `25 / 26` English answers naming chemicals cited only retrieved chemicals (`53.4%` mean chemical recall across `37` traces with retrieved chemicals; `71.2%` liquid spray-dose retention across `51` traces with `6` unretrieved liquid rates).
- **Paired truncation & offline audits:** Raising the chunk limit from `400` to `1,500` characters on `12` cases lifted retrieved chemical mentions `10 → 32` and advised chemical mentions `4 → 14`. Offline audits also caught a `CHEM_1`/`CHEM_10` masking collision (`16 / 325` pairs corrupted), a duplicate safety-warning append in batch execution, untranslated query intent routing in `src/pipeline.py`, and rate-limiting (`TooManyRequests`) on unauthenticated `GoogleTranslator` calls.

## Fixes Applied in `src/`

Following the full-system evaluation (audited prior to patching), these targeted fixes are now implemented in `src/`:
1. [`src/retriever.py`](src/retriever.py): Raised `MAX_CHUNK_CHARS` from `400` to `1500` in `build_rag_context`.
2. [`src/pipeline.py`](src/pipeline.py): Changed `_restore_chemicals` to restore longest keys first (`0/325` collisions), forwarded `english_question` to `advisor.generate(...)`, and restricted post-generation `_validate_advice` to the `RAG-only` fallback path.
3. [`src/advisor.py`](src/advisor.py): Made `_validate_advice` idempotent and added `_apply_stage1_gate` so Stage-1 healthy/non-leaf reads emit a visual-caution note instead of silently suppressing high-confidence (`>= 80%`) diseased predictions.

## Evidence & Repository Contents

| Item | Location |
|---|---|
| Core pipeline modules | [`src/`](src/) (`vision.py`, `retriever.py`, `knowledge_base.py`, `advisor.py`, `pipeline.py`, `translator.py`, `app.py`) |
| Full-system eval notebook | [`notebooks/cropquery-system-eval.ipynb`](notebooks/cropquery-system-eval.ipynb) |
| Frozen split & audits | [`data/split_manifest_v1.csv`](data/split_manifest_v1.csv), [`results/split_audit_v1.json`](results/split_audit_v1.json), [`results/source_inventory_v1.json`](results/source_inventory_v1.json), [`results/kisan_count_audit.json`](results/kisan_count_audit.json) |
| Earlier baseline artifacts | [`results/vision_clean_resnet_v1/summary.json`](results/vision_clean_resnet_v1/summary.json), [`results/archived_text_probe_audit.json`](results/archived_text_probe_audit.json) |
| Implementation notes | [`docs/implementation_details.md`](docs/implementation_details.md), [`docs/walkthrough.md`](docs/walkthrough.md) |

## Current Limits

- Agronomic correctness and field dosage safety have not been validated by licensed plant pathologists.
- Live multi-language translation could not be benchmarked end to end because unauthenticated `GoogleTranslator` requests were throttled (`TooManyRequests`).
- The `11` classes without crop coverage in the local treatment list still rely on unfiltered ChromaDB fallback until curated entries are expanded.

CropQuery was developed under the PRISM AI Mentorship Program using nine public image datasets and the public [Kisan Call Centre dataset](https://huggingface.co/datasets/Franklin01/Dataset_prep01).
