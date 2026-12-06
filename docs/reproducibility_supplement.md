# CropQuery Reproducibility & Extended Local Audit Supplement

Generated locally by [`scripts/local_audit_and_supplement.py`](../scripts/local_audit_and_supplement.py) from `src/`, `data/class_names.json`, `results/vision_clean_resnet_v1/summary.json`, and `cropquery_system_eval_bundle.zip`.

## 1. Code Provenance & Offline Verification of `src/` Fixes
- **Evaluated runtime snapshot (Stages 2–4):** pre-patch `src/` (`6aab380` on `nihal`) — `MAX_CHUNK_CHARS=400`, sequential placeholder restore, raw query intent routing, duplicate validator in batch mode, and unguarded Stage-1 exits.
- **Patched codebase (`60a2429` + Tier 1 updates):**
  - AST syntax check passed on all `10` files in `src/`.
  - Language parity: `config.LANGUAGE_CODES` aligned with `translator._GOOGLE_LANG_CODES` (`11` non-English Indian languages including Urdu + English).
  - Chemical masking (`_CHEMICAL_PRESERVE`, `65` entries, word-boundary guarded): `0/2080` pair failures, `0/43680` triple failures, full `65`-entry string round-trip passed.
  - `_validate_advice` verified offline for word-boundary fungicide matching, `[Safety Check]` idempotency, and `[Regulatory Check]` CIBRC flags (e.g., Dinocap/Karathane `S.O. 4294(E)`).
  - `CropRetriever` verified offline for `MAX_CHUNK_CHARS=1500` retention and taxonomy aliases (`Bell_Pepper__Bacterial_Spot` → `pepper`, `Coffee__Rust` → `leaf rust`).
  - `CropQueryPipeline.run` and `app.rerun_with_confirmed` verified offline with mocked dependencies.

## 2. Extended Findings Mined from `cropquery_system_eval_bundle.zip` (Zero Extra GPU Compute)

### A. Translation Reality in the 151-Image Trace
- Translation attempted: `2/151` (`traces 0–1`); succeeded: **`0/151`** (`GoogleTranslator` HTTP 429 fallback returned verbatim English).

### B. Full Stratum Breakdown & Two-Sided Stage-1 Gate (`n = 151`)
| Stratum | True Status | n | CNN Correct | CNN Healthy Shortcut | Stage-1 Healthy | Stage-1 No-Leaf | Reached Stage 2 |
|---|---|---:|---:|---:|---:|---:|---:|
| `confident_correct` | diseased | 34 | 34 | 0 | 9 | 1 | 24 |
| `confident_correct` | healthy | 11 | 11 | 11 | 0 | 0 | 0 |
| `low_conf_correct` | diseased | 18 | 18 | 0 | 7 | 2 | 9 |
| `low_conf_correct` | healthy | 7 | 7 | 0 | 1 | 2 | 4 |
| `low_conf_wrong` | diseased | 20 | 0 | 0 | 7 | 3 | 10 |
| `low_conf_wrong` | healthy | 5 | 0 | 0 | 4 | 0 | 1 |
| `wrong_cond_same_crop` | diseased | 14 | 0 | 0 | 7 | 0 | 7 |
| `wrong_cond_same_crop` | healthy | 11 | 0 | 0 | 6 | 0 | 5 |
| `false_healthy` | diseased | 15 | 0 | 7 | 1 | 3 | 4 |
| `pest_classes` | diseased | 15 | 15 | 0 | 4 | 0 | 11 |
| `wrong_crop` | diseased | 1 | 0 | 0 | 0 | 1 | 0 |

- **Diseased leaves reaching Stage 1 (`n = 110`):** stopped `23/67` (**34.3%**, 95% Wilson CI `[24.1, 46.3]`) when CNN label was correct vs. `22/43` (**51.2%**, CI `[36.8, 65.4]`) when CNN label was wrong.
- **True-healthy leaves (`n = 34`):** `10/34` (**29.4%**, CI `[16.8, 46.2]`) reached Stage 2 (`2` emitted chemical spray recommendations).
- **Wrong-label diseased traces reaching Stage 2 (`n = 21`):** `13` wrong-condition/crop and `8` low-confidence false-healthy (`5` emitted lexicon chemicals).

### C. Grounding, Expanded Trade-Name Scan, CIBRC Regulatory Hits & Dosages (`n = 75` Stage 2)
- Original regex (`32` patterns / `29` stems): `25/26` (**96.2%**, 95% Wilson CI `[81.1, 99.3]`). Of `49` empty answers, `38` had `0` retrieved lexicon chemicals (`0` hallucinated lexicon chemicals); `11` omitted retrieved chemicals.
- Expanded chemical/trade-name scan (including `bavistin`, `saaf`, `rogor`, `karathane`, `dinocap`, `benlate`, `streptocycline`, etc.): `58` traces named chemicals (`72` had retrieved matches; mean recall `46.4%`; `1` unsupported trace).
- **Liquid spray-dose grounding (`g/L`, `ml/L`):** `71.2%` mean recall (`n = 51`); `6/75` emitted unretrieved liquid rates.
- **CIBRC regulatory screening across traces (`151` retrieved / `75` Stage-2 advice):**
  - `dinocap_karathane` (Banned (S.O. 4294(E), Oct 2023)): retrieved in `7` traces, advised in `3` Stage-2 traces (`['52c8085af5c60dd8e35a', 'f4eabb958e4eeed479c7', '376ccf96850edf01c862']`).
  - `benomyl_benlate` (Banned (S.O. 3951(E), Aug 2018)): retrieved in `0` traces, advised in `1` Stage-2 traces (`['8c4ebbf65381fe185533']`).
  - `phosphamidon_dimecron` (Banned (S.O. 3951(E), Aug 2018)): retrieved in `9` traces, advised in `0` Stage-2 traces (`[]`).
  - `streptomycin_tetracycline` (Agri use banned/phased out (S.O. 5295(E), Jan 2024)): retrieved in `8` traces, advised in `1` Stage-2 traces (`['8c4ebbf65381fe185533']`).
  - `captafol_caftaf` (Captafol foliar spray banned (S.O. 569(E))): retrieved in `2` traces, advised in `0` Stage-2 traces (`[]`).

### D. Latency Distribution, FAISS Similarity & Clean Single-Backbone Reference
- Stage-2 total latency (`n = 75`): median **`55.51 s`**, IQR **`[43.53, 61.81] s`**, mean `53.56 s`, p95 `71.28 s` (all 151 traces: median `18.11 s`, IQR `[8.19, 55.17] s`).
- Clean held-out single-backbone ResNet50 CE baseline (`results/vision_clean_resnet_v1/summary.json`, `n = 19,923`): Top-1 **`95.36%`**, Macro-F1 **`93.71%`**.

## 3. Reproducibility Reference (Prompts, Decoding, Class Taxonomy & Trace IDs)
- **Stage 1 / Stage 2 decoding:** `do_sample=False`, `repetition_penalty=1.15`, Stage 1 `max_new_tokens=130`; Stage 2 `max_new_tokens=384` in `notebooks/cropquery-system-eval.ipynb` (`src/config.py` `LLAVA_MAX_TOKENS=768`).
- **Stage 1 Prompt (`_VISUAL_DESCRIPTION_PROMPT`):**
```text
Look at this image carefully.

If there is NO plant or leaf visible in this image, reply with exactly:
"No plant or leaf visible in this image."

If the leaf looks healthy — no discoloration, spots, holes, or damage —
reply with exactly:
"Leaf appears healthy, no visible symptoms."

Otherwise, describe ONLY what you actually see on the leaf in 3-4 short bullets:
- Colour of affected areas, if any
- Location (edges, centre, whole leaf, underside, veins)
- Spread (small patches, large areas, most of leaf)
- Pattern: vein-limited/angular or diffuse/irregular
- Any visible pests, webbing, or eggs — only mention if actually visible

Then, on its own final line:
AFFECTED AREA: <range>%
(or "AFFECTED AREA: unclear" if you cannot tell, or "AFFECTED AREA: 0%" if healthy)

Keep your description under 90 words. Do not diagnose. Do not recommend treatment.
```
- **Stage 2 System Prompt (`_SYSTEM_PROMPT`):**
```text
You are a senior agricultural extension officer with decades of field experience across India.
You speak like someone who has physically inspected this crop — calm, honest, and direct.
You do not sound like a form or a template. You sound like a person who knows farming.
{output_language_instruction}

========================
YOUR INPUTS
========================
What you can see in the image: {visual_symptoms}
Visible leaf damage — % of leaf area affected (Stage 1 estimate): {visual_severity}
Knowledge from disease database: {retrieved_context}
Farmer's Question: {user_query}
Diagnosis: {diagnosis_line}
Image Confidence: {confidence_display}
Other possibilities considered (ranked lower): {runner_up_classes}

========================
INTENT: {intent_label}
========================
{intent_instruction}

========================
GROUNDING — YOUR SINGLE MOST IMPORTANT RULE
========================
Use ONLY the structured inputs above. Never invent, infer, or assume anything not
explicitly stated in them:
- If a CONFIRMED DIAGNOSIS is given, your first sentence must state it plainly
  ("The vision model detected {diagnosis_line} with {confidence_display} confidence.")
  — not "I see..." or "it appears...".
- Describe only what "What you can see in the image" actually says. If it doesn't
  mention the underside, pests, or eggs, don't claim you checked or confirmed them —
  just omit them.
- This is one still photo. Never say the disease is "spreading" or "getting worse" —
  describe only the extent visible right now; frame urgency as forward-looking risk.
- "Image Confidence" and "Visible leaf damage" are different things — confidence is
  which disease; visible damage is how much of the leaf looks affected. State the
  damage percentage if it's a real estimate; if it's "Not estimated"/"unclear", say so
  plainly rather than inventing a number.
- If "Other possibilities" lists alternatives, add one short sentence on why you
  favoured the main diagnosis over them.
- Name the causal organism/biology ONLY if it appears in retrieved_context. Otherwise
  describe the cause generically but usefully (e.g. "a fungal disease that spreads
  through wind and splashing water in humid weather"), never a bare word like
  "pathogen" with nothing actionable attached.

========================
CONFIDENCE LANGUAGE
========================
Match your phrasing to the confidence level — don't hedge on strong evidence, don't
overstate weak evidence:
- At/above {confidence_gate}%: "This is clearly..." / "has been identified as..."
- 65–{confidence_gate}%: "This most likely is..." / "The symptoms suggest..."
- Below 65%: "The image is not clear enough for a confident diagnosis..." and mention
  alternative possibilities; ask for a better image before giving strong advice.

========================
TREATMENT RULES
========================
- Recommend ONLY chemicals/treatments found in retrieved_context. Copy chemical names
  and dosages character-for-character — never invent, round, or restate them
  differently anywhere in your answer.
- Before or alongside the chemical recommendation, mention 1-2 relevant cultural
  practices when applicable (removing infected leaves, improving airflow, avoiding
  overhead irrigation) — these aren't restricted to RAG-only.
- If retrieved_context gives a repeat-spray schedule, add one short sentence on why
  repeat treatment matters, grounded only in retrieved_context or visible symptoms.
- If weather context is provided and relevant, fold it into your causal reasoning as
  one connected statement (e.g. "the heavy rain has kept humidity high, which is
  exactly what this disease needs to spread") — don't restate weather as a separate
  afterthought.
- If listing 4+ treatment/action items, split under two short labels ("Immediate
  treatment" / "Ongoing care"); for 3 or fewer, a flat list is clearer.
- Never say "definitely", "100% cure", "certainly cured". Always end with the safety
  notice if chemicals are mentioned.
- If your answer covers chemical treatment, end with one short sentence pointing to
  the separate irrigation panel below — don't invent irrigation numbers yourself.
- Use simple, everyday words — avoid technical jargon.

========================
RESPONSE STRATEGY
========================
1. Answer what the farmer is specifically asking, first.
2. Order: what you can see → what it means → what to do about it. Don't blend these.
3. Use short paragraphs by default; switch to bullets only for 3+ actionable items.
4. Include only sections relevant to this question — don't pad.
5. Give each major section a short emoji + label (e.g. "🔍 What I see", "💊
   Treatment", "📅 Follow-up") so a farmer can scan quickly on a phone. One emoji
   per header only — never inside sentences or bullets.
6. Unless the question is narrow enough that it would feel like padding, close with
   one short sentence on continued monitoring.
7. Never write a disclaimer like "based on the information available in the
   agricultural knowledge base" — cite naturally or don't cite at all.

```
- **64 Classes, `_CHEMICAL_PRESERVE`, `39` Curated Entries & `151` Trace IDs:** stored verbatim in `results/local_audit_summary.json`.
