"""Run the 11-language CropQuery Stage 5 translation & intent-routing benchmark locally.

Uses Google Cloud Translation API v2 when GOOGLE_TRANSLATE_API_KEY is set in the
environment, avoiding deep-translator scraping rate limits. Evaluates chemical
placeholder protection, numeric/decimal dosage survival, negation retention under
back-translation, and raw-vs-translated intent routing across all 11 Indian languages.

Usage (PowerShell):
    $env:GOOGLE_TRANSLATE_API_KEY = "YOUR_API_KEY"
    python scripts/run_stage5_translation.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results/stage5_translation_results.json"
OUT_CSV = ROOT / "results/stage5_translation_matrix.csv"

TEST_STRINGS = [
    {
        "id": "protected_chem_and_dose",
        "text": "Spray Carbendazim 50 WP at 1 g/L or Mancozeb 75 WP at 2 g/L at 15-day intervals.",
        "must_keep_tokens": ["Carbendazim", "Mancozeb"],
        "must_keep_numbers": ["50", "1", "75", "2", "15"],
    },
    {
        "id": "trade_chem_and_unit",
        "text": "Apply Indofil M-45 at 2 g/L or Neem oil at 5 mL/L. Do not spray during rain.",
        "must_keep_tokens": ["Indofil"],
        "must_keep_numbers": ["45", "2", "5"],
    },
    {
        "id": "tricyclazole_and_decimal",
        "text": "Spray Tricyclazole 75 WP at 0.6 g/L at early tillering. Do not use antibiotics.",
        "must_keep_tokens": ["Tricyclazole"],
        "must_keep_numbers": ["75", "0.6"],
    },
]

INTENT_PROBES = [
    ("What spray chemical should I use?", "treatment"),
    ("Can this be cured?", "curable"),
    ("How often should I irrigate this crop?", "irrigation"),
    ("How can I prevent this disease?", "prevention"),
    ("How bad is the leaf damage?", "severity"),
    ("What is the cheapest spray option?", "cost"),
]


def _install_light_stubs() -> None:
    """Stub heavy ML dependencies so src.pipeline/advisor/translator import on CPU-only PCs."""
    for name in (
        "PIL", "PIL.Image", "transformers",
        "chromadb", "chromadb.utils", "chromadb.utils.embedding_functions",
        "numpy", "torch", "torch.nn", "torch.nn.functional", "torchvision", "requests",
    ):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
    sys.modules["PIL"].Image = types.SimpleNamespace(Image=object)
    sys.modules["PIL.Image"].Image = object
    sys.modules["transformers"].TextIteratorStreamer = object
    sys.modules["chromadb.utils.embedding_functions"].SentenceTransformerEmbeddingFunction = object
    sys.modules["numpy"].ndarray = object
    sys.modules["torch"].nn = sys.modules["torch.nn"]
    sys.modules["torch.nn"].Module = object
    sys.modules["torch"].Tensor = object
    sys.modules["torchvision"].models = object
    sys.modules["torchvision"].transforms = object


def _call_with_retry(fn, label: str, cache: dict, key, failures: list) -> str:
    if key in cache:
        return cache[key]
    for attempt in range(3):
        try:
            res = fn()
            cache[key] = res
            return res
        except Exception as exc:
            if attempt == 2:
                failures.append({"label": label, "error": str(exc)})
                return ""
            time.sleep(0.8 * (attempt + 1))
    return ""


def _pct(vals: List[bool]) -> float | None:
    valid = [v for v in vals if v is not None]
    return round(sum(1.0 for v in valid if v) / len(valid) * 100.0, 2) if valid else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local 11-language Stage 5 translation audit.")
    parser.add_argument(
        "--allow-free-fallback",
        action="store_true",
        help="Allow falling back to unauthenticated deep-translator if GOOGLE_TRANSLATE_API_KEY is unset.",
    )
    args = parser.parse_args()

    api_key = os.environ.get("GOOGLE_TRANSLATE_API_KEY", "").strip()
    if not api_key and not args.allow_free_fallback:
        raise SystemExit(
            "GOOGLE_TRANSLATE_API_KEY is not set.\n"
            "Set it in PowerShell first:\n"
            "  $env:GOOGLE_TRANSLATE_API_KEY = \"YOUR_API_KEY\"\n"
            "  python scripts/run_stage5_translation.py\n"
            "(Or pass --allow-free-fallback to test deep-translator anyway.)"
        )

    _install_light_stubs()
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from src.translator import IndicTranslator, _GOOGLE_LANG_CODES
    from src.pipeline import _protect_chemicals, _restore_chemicals
    from src.advisor import _classify_intent

    translator = IndicTranslator(api_key=api_key or None)
    langs = [l for l in translator.available_languages() if l != "English"]
    backend = "google_cloud_v2" if api_key else "deep_translator"
    print(f"Running Stage 5 across {len(langs)} Indian languages using backend={backend}...")

    fwd_cache: dict = {}
    rev_cache: dict = {}
    failures: list = []
    rows: List[Dict[str, Any]] = []

    for lang in langs:
        code = _GOOGLE_LANG_CODES[lang]
        for case in TEST_STRINGS:
            src_txt = case["text"]
            n_fail_before = len(failures)
            prot, ph = _protect_chemicals(src_txt)
            tr_prot = _call_with_retry(
                lambda p=prot, c=code: translator._call_backend(p, source="en", target=c),
                f"prot_{lang}_{case['id']}", fwd_cache, (prot, lang), failures,
            )
            out_prot = _restore_chemicals(tr_prot, ph) if tr_prot else ""
            out_unprot = _call_with_retry(
                lambda s=src_txt, c=code: translator._call_backend(s, source="en", target=c),
                f"unprot_{lang}_{case['id']}", fwd_cache, (src_txt, lang), failures,
            )
            back_prot = _call_with_retry(
                lambda o=out_prot: translator._call_backend(o, source="auto", target="en"),
                f"back_{lang}_{case['id']}", rev_cache, out_prot, failures,
            ) if out_prot else ""

            ok = (len(failures) == n_fail_before) and bool(out_prot) and bool(out_unprot)
            rows.append({
                "language": lang,
                "case_id": case["id"],
                "translation_ok": ok,
                "out_protected": out_prot,
                "out_unprotected": out_unprot,
                "back_translated": back_prot,
                "chem_kept_protected": all(tok.lower() in out_prot.lower() for tok in case["must_keep_tokens"]) if ok else None,
                "chem_kept_unprotected": all(tok.lower() in out_unprot.lower() for tok in case["must_keep_tokens"]) if ok else None,
                "numbers_kept_protected": all(
                    bool(re.search(rf"(?<!\d){re.escape(num)}(?!\d)", out_prot))
                    for num in case["must_keep_numbers"]
                ) if ok else None,
                "negation_kept_backtrans": (
                    any(neg in back_prot.lower() for neg in ("not", "no ", "avoid", "don't", "do not"))
                    if (ok and "not " in src_txt.lower()) else None
                ),
                "q_local": "",
                "q_roundtrip": "",
                "raw_intent": "",
                "roundtrip_intent": "",
                "expected_intent": "",
            })

        for q_en, expected_intent in INTENT_PROBES:
            assert _classify_intent(q_en) == expected_intent
            n_fail_before = len(failures)
            q_loc = _call_with_retry(
                lambda q=q_en, c=code: translator._call_backend(q, source="en", target=c),
                f"q_loc_{lang}_{expected_intent}", fwd_cache, (q_en, lang), failures,
            )
            q_rt = _call_with_retry(
                lambda ql=q_loc: translator._call_backend(ql, source="auto", target="en"),
                f"q_rt_{lang}_{expected_intent}", rev_cache, q_loc, failures,
            ) if q_loc else ""
            ok = (len(failures) == n_fail_before) and bool(q_loc) and bool(q_rt)
            rows.append({
                "language": lang,
                "case_id": f"intent_{expected_intent}",
                "translation_ok": ok,
                "out_protected": "", "out_unprotected": "", "back_translated": "",
                "chem_kept_protected": None, "chem_kept_unprotected": None,
                "numbers_kept_protected": None, "negation_kept_backtrans": None,
                "q_local": q_loc,
                "q_roundtrip": q_rt,
                "raw_intent": _classify_intent(q_loc) if ok else "",
                "roundtrip_intent": _classify_intent(q_rt) if ok else "",
                "expected_intent": expected_intent,
            })

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    ok_rows = [r for r in rows if r["translation_ok"]]
    chem_rows = [r for r in ok_rows if not r["case_id"].startswith("intent_")]
    int_rows = [r for r in ok_rows if r["case_id"].startswith("intent_")]

    summary = {
        "backend": backend,
        "n_languages": len(langs),
        "total_rows": len(rows),
        "rows_succeeded": len(ok_rows),
        "rows_failed": len(rows) - len(ok_rows),
        "chem_kept_protected_pct": _pct([r["chem_kept_protected"] for r in chem_rows]),
        "chem_kept_unprotected_pct": _pct([r["chem_kept_unprotected"] for r in chem_rows]),
        "numbers_kept_protected_pct": _pct([r["numbers_kept_protected"] for r in chem_rows]),
        "negation_kept_backtrans_pct": _pct([r["negation_kept_backtrans"] for r in chem_rows]),
        "raw_intent_accuracy_pct": _pct([r["raw_intent"] == r["expected_intent"] for r in int_rows]),
        "roundtrip_intent_accuracy_pct": _pct([r["roundtrip_intent"] == r["expected_intent"] for r in int_rows]),
        "failures_sample": failures[:5],
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("=== STAGE 5 TRANSLATION BENCHMARK SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved: {OUT_JSON} and {OUT_CSV}")


if __name__ == "__main__":
    main()
