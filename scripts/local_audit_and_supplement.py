"""Offline verification of src/ fixes and empirical/reproducibility mining of the eval bundle.

Runs locally without GPUs or external API calls. Verifies updated src/ modules
using lightweight stubs for heavy runtime dependencies, recomputes Wilson 95% CIs,
two-sided gate breakdowns, error-propagation counts, expanded chemical/trade-name
and Indian CIBRC regulatory hits, liquid spray-dose recall, FAISS similarity bins,
and latency distributions from cropquery_system_eval_bundle.zip.
"""
from __future__ import annotations

import ast
import collections
import csv
import io
import itertools
import json
import math
import re
import statistics
import sys
import types
import zipfile
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "cropquery_system_eval_bundle.zip"
CLEAN_RESNET = ROOT / "results/vision_clean_resnet_v1/summary.json"
CLASS_NAMES_FILE = ROOT / "data/class_names.json"
AGROBENCH_FILE = ROOT / "data/agrobench.json"
EVAL_NOTEBOOK_FILE = ROOT / "notebooks/cropquery-system-eval.ipynb"
OUT_JSON = ROOT / "results/local_audit_summary.json"
OUT_MD = ROOT / "docs/reproducibility_supplement.md"


def wilson_ci_pct(k: int, n: int, z: float = 1.959963984540054) -> List[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n) / denom
    return [round(max(0.0, center - half) * 100.0, 1), round(min(1.0, center + half) * 100.0, 1)]


def quantile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def install_stubs() -> None:
    """Stub heavy optional packages so src/ can be imported and tested locally."""
    stub_names = [
        "PIL", "PIL.Image", "transformers",
        "chromadb", "chromadb.utils", "chromadb.utils.embedding_functions",
        "numpy", "torch", "torch.nn", "torch.nn.functional", "torchvision",
        "requests", "gradio",
    ]
    for name in stub_names:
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

    class _DummyGradio:
        def __getattr__(self, _name: str):
            def _callable(*args, **kwargs):
                class _Ctx:
                    def __enter__(self):
                        return self
                    def __exit__(self, *exc):
                        return False
                    def click(self, *a, **kw):
                        return None
                return _Ctx()
            return _callable
    sys.modules["gradio"] = _DummyGradio()


def run_offline_src_tests() -> Dict[str, Any]:
    """Run deterministic offline checks across all src/ modules."""
    py_files = sorted((ROOT / "src").glob("*.py"))
    for py in py_files:
        ast.parse(py.read_text(encoding="utf-8"), filename=str(py))

    install_stubs()
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from src.config import LANGUAGE_CODES, CONFIDENCE_GATE, LLAVA_MAX_TOKENS
    from src.translator import IndicTranslator
    from src.pipeline import (
        _CHEMICAL_PRESERVE, _protect_chemicals, _restore_chemicals, CropQueryPipeline,
    )
    from src.advisor import (
        _validate_advice, _apply_stage1_gate, _classify_intent,
        _HEALTHY_RESPONSE, _NO_LEAF_RESPONSE,
        _VISUAL_DESCRIPTION_PROMPT, _SYSTEM_PROMPT,
    )
    from src.retriever import CropRetriever, _CROP_ALIASES, _CONDITION_ALIASES
    from src.knowledge_base import (
        _build_agrobench_chunks, _infer_kisan_crop, _contains_banned_kisan_chemical, _normalize_label,
    )
    import src.app as app_mod

    # 0. Verify updated data/agrobench.json covers all 64 classes with 0 banned chemicals
    cls64 = json.loads(CLASS_NAMES_FILE.read_text(encoding="utf-8"))
    agro_chunks = _build_agrobench_chunks()
    agro_pairs = {(c["metadata"]["crop_norm"], c["metadata"]["condition_norm"]) for c in agro_chunks}
    uncovered = [
        cname for cname in cls64
        if (_normalize_label(cname.split("__")[0]), _normalize_label(cname.split("__")[1])) not in agro_pairs
    ]
    assert uncovered == [], f"Uncovered classes in agrobench.json: {uncovered}"
    banned_in_agro = [
        c["id"] for c in agro_chunks if _contains_banned_kisan_chemical(c["text"])
    ]
    assert banned_in_agro == [], f"Banned chemicals in agrobench.json: {banned_in_agro}"

    # Verify Kisan crop inference & banned screening
    assert _infer_kisan_crop("leaf blight of paddy", "spray copper oxychloride") == "rice"
    assert _infer_kisan_crop("mosaic in tapioca", "rogue infected plants") == "cassava"
    assert _infer_kisan_crop("capsicum leaf spot", "spray copper") == "bell pepper"
    assert _infer_kisan_crop("peach bacterial spot", "apply copper") == "peach"
    assert _infer_kisan_crop("leaf blight of coconut", "apply bavistin") == "general"
    assert _infer_kisan_crop("rust in rice and wheat", "spray propiconazole") == "general"
    assert _contains_banned_kisan_chemical("Farmer Query: powdery mildew\nExpert Answer: spray karathen")
    assert _contains_banned_kisan_chemical("Farmer Query: aphid\nExpert Answer: spray dimacron")
    assert not _contains_banned_kisan_chemical("Note: Antibiotics (streptomycin) are banned for vegetable use in India.")

    # Verify IndicTranslator Cloud API v2 path offline with mocked urlopen
    import urllib.request
    captured_reqs = []
    class _FakeResp:
        def __init__(self, txt):
            self._txt = txt
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def read(self):
            return json.dumps({"data": {"translations": [{"translatedText": self._txt}]}}).encode("utf-8")
    orig_urlopen = urllib.request.urlopen
    def _mock_urlopen(req, timeout=20):
        captured_reqs.append((req.full_url, json.loads(req.data.decode("utf-8"))))
        return _FakeResp("Carbendazim &#39;ok&#39;")
    urllib.request.urlopen = _mock_urlopen
    try:
        tr_api = IndicTranslator(api_key="DUMMY_TEST_KEY")
        out_tr = tr_api.translate("Spray Carbendazim", "Hindi")
        out_en = tr_api.to_english("स्प्रे करें")
        assert out_tr == "Carbendazim 'ok'" and out_en == "Carbendazim 'ok'"
        assert "DUMMY_TEST_KEY" in captured_reqs[0][0]
        assert captured_reqs[0][1]["source"] == "en" and captured_reqs[0][1]["target"] == "hi"
        assert "source" not in captured_reqs[1][1] and captured_reqs[1][1]["target"] == "en"
    finally:
        urllib.request.urlopen = orig_urlopen

    # Verify notebook JSON & all code cell syntax
    nb_obj = json.loads(EVAL_NOTEBOOK_FILE.read_text(encoding="utf-8"))
    for cell in nb_obj["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))

    # 1. Config & translator language parity
    trans_langs = set(IndicTranslator.available_languages())
    cfg_langs = set(LANGUAGE_CODES.keys())
    assert trans_langs == cfg_langs, f"Language mismatch: {trans_langs ^ cfg_langs}"
    assert len(trans_langs) == 12  # 11 non-English + English

    # 2. Chemical placeholder round-trip: C(N,2) pairs, C(N,3) triples, all N, and word boundaries
    n_chem = len(_CHEMICAL_PRESERVE)
    pair_failures = 0
    total_pairs = 0
    for a, b in itertools.combinations(_CHEMICAL_PRESERVE, 2):
        total_pairs += 1
        s = f"{a} then {b}."
        if _restore_chemicals(*_protect_chemicals(s)) != s:
            pair_failures += 1
    assert pair_failures == 0

    triple_failures = 0
    total_triples = 0
    for a, b, c in itertools.combinations(_CHEMICAL_PRESERVE, 3):
        total_triples += 1
        s = f"Use {a}, {b}, or {c}."
        if _restore_chemicals(*_protect_chemicals(s)) != s:
            triple_failures += 1
    assert triple_failures == 0

    all_joined = ", ".join(_CHEMICAL_PRESERVE)
    assert _restore_chemicals(*_protect_chemicals(all_joined)) == all_joined

    # Word-boundary non-collision (e.g., 'Sevin' should not match 'Seving' or 'Seventh')
    non_chem = "Apply seven drops during saving season."
    prot_non, ph_non = _protect_chemicals(non_chem)
    assert ph_non == {} and prot_non == non_chem

    # 3. Validator word-boundary, deterministic ordering, idempotency, and CIBRC regulatory checks
    pest_adv = _validate_advice("Spray Bavistin or Carbendazim at 1 g/L.", "Cashew__Leaf_Miner")
    assert "[Safety Check]" in pest_adv and "Bavistin, Carbendazim" in pest_adv
    assert _validate_advice(pest_adv, "Cashew__Leaf_Miner") == pest_adv  # idempotent
    assert "[Safety Check]" not in _validate_advice("Water the soil.", "Cashew__Leaf_Miner")

    reg_adv = _validate_advice("Use Karathane (Dinocap) 1 mL/L.", "Pea__Powdery_Mildew")
    assert "[Regulatory Check]" in reg_adv and "S.O. 4294(E)" in reg_adv
    assert _validate_advice(reg_adv, "Pea__Powdery_Mildew") == reg_adv  # idempotent

    # 4. Retriever MAX_CHUNK_CHARS=1500 & alias resolution
    r_dummy = CropRetriever.__new__(CropRetriever)
    long_text = ("Leaf shows yellow spots across the lamina. " * 12) + "Chemical control: Spray Carbendazim 50 WP at 1 g/L."
    assert 400 < len(long_text) < 1500
    rag_ctx = r_dummy.build_rag_context([{"text": long_text, "metadata": {"source": "agrobench", "crop": "Tomato", "condition": "Early Blight"}}])
    assert "Carbendazim 50 WP" in rag_ctx

    class _FakeCollection:
        def __init__(self):
            self.calls = []
        def query(self, query_texts, n_results, where=None, include=None):
            self.calls.append(where)
            conds = {k: v["$eq"] for item in (where or {}).get("$and", []) for k, v in item.items()}
            if where == {"source": {"$eq": "kisan_call_centre"}}:
                return {"documents": [["General Kisan chunk"]], "metadatas": [[{"source": "kisan_call_centre", "crop_norm": "general"}]], "distances": [[0.2]]}
            if conds.get("source") == "kisan_call_centre" and conds.get("crop_norm") == "coffee":
                return {"documents": [["Coffee Kisan chunk"]], "metadatas": [[{"source": "kisan_call_centre", "crop_norm": "coffee"}]], "distances": [[0.15]]}
            if conds.get("source") == "kisan_call_centre":
                return {"documents": [[]], "metadatas": [[]], "distances": [[]]}
            if conds.get("crop_norm") == "coffee" and conds.get("condition_norm") == "leaf rust":
                return {"documents": [["Coffee Leaf Rust sheet"]], "metadatas": [[{"source": "agrobench", "crop": "Coffee", "condition": "Leaf Rust"}]], "distances": [[0.1]]}
            if conds.get("crop_norm") == "pepper" and conds.get("condition_norm") == "bacterial spot":
                return {"documents": [["Pepper Bacterial Spot sheet"]], "metadatas": [[{"source": "agrobench", "crop": "Pepper", "condition": "Bacterial Spot"}]], "distances": [[0.1]]}
            return {"documents": [[]], "metadatas": [[]], "distances": [[]]}

    fake_col = _FakeCollection()
    r_dummy.collection = fake_col
    r_dummy.top_k = 5
    coffee_res = r_dummy.retrieve("Coffee__Rust", "What spray?")
    pepper_res = r_dummy.retrieve("Bell_Pepper__Bacterial_Spot", "What spray?")
    assert coffee_res[0]["text"] == "Coffee Leaf Rust sheet"
    assert coffee_res[1]["text"] == "Coffee Kisan chunk"
    assert coffee_res[2]["text"] == "General Kisan chunk"
    assert pepper_res[0]["text"] == "Pepper Bacterial Spot sheet"

    # 5. Stage-1 gate & pipeline forwarding
    gate_resp, caution_desc = _apply_stage1_gate("Leaf appears healthy, no visible symptoms.", "Cassava__Mosaic_Disease", 92.0)
    assert gate_resp is None and "[Stage-1 Visual Caution:" in caution_desc
    low_resp, _ = _apply_stage1_gate("Leaf appears healthy, no visible symptoms.", "Cassava__Mosaic_Disease", 65.0)
    assert low_resp == _HEALTHY_RESPONSE
    nl_resp, _ = _apply_stage1_gate("No plant or leaf visible in this image.", "Rice__Leaf_Blast", 60.0)
    assert nl_resp == _NO_LEAF_RESPONSE

    # 6. Pipeline.run forwarding & app.rerun_with_confirmed RAG-only validation
    captured = {}
    p = CropQueryPipeline.__new__(CropQueryPipeline)
    p.vision = types.SimpleNamespace(
        predict=lambda img: ([("Cashew__Leaf_Miner", 91.0)], object()),
        gate=lambda preds, t: ("Cashew__Leaf_Miner", False, None),
    )
    p.context_fetcher = types.SimpleNamespace(
        get_weather=lambda: {}, get_location=lambda: {}, get_irrigation_advice=lambda **kw: ""
    )
    p.translator = types.SimpleNamespace(
        to_english=lambda q: "which spray should I use",
        translate=lambda txt, lang: txt,
    )
    p.retriever = types.SimpleNamespace(
        retrieve=lambda predicted_class, farmer_question: [],
        build_rag_context=lambda chunks: "Spray Carbendazim 50 WP at 1 g/L.",
    )
    def _fake_generate(**kwargs):
        captured["advisor_q"] = kwargs["farmer_question"]
        return _validate_advice("Use Carbendazim 50 WP.", kwargs["resnet_hint"])
    p.advisor = types.SimpleNamespace(generate=_fake_generate)
    res_adv = p.run(object(), "कौन सी दवा छिड़कें?", target_language="English")
    assert captured["advisor_q"] == "which spray should I use"
    assert res_adv.english_advice.count("[Safety Check]") == 1

    p.advisor = None
    res_rag = p.run(object(), "कौन सी दवा छिड़कें?", target_language="English")
    assert res_rag.english_advice.count("[Safety Check]") == 1

    app_mod.pipeline = p
    rag_confirm = app_mod.rerun_with_confirmed(object(), "What spray?", "English", "Cashew__Leaf_Miner (91%)")
    assert rag_confirm.count("[Safety Check]") == 1

    return {
        "ast_files_checked": len(py_files),
        "agrobench_entries_verified": len(agro_chunks),
        "agrobench_64class_exact_coverage": "64/64",
        "agrobench_banned_chemicals": 0,
        "notebook_ast_ok": True,
        "language_codes_aligned": len(cfg_langs) - 1,
        "chemical_preserve_count": n_chem,
        "pairs_tested": total_pairs,
        "pair_failures": pair_failures,
        "triples_tested": total_triples,
        "triple_failures": triple_failures,
        "all_joined_roundtrip_ok": True,
        "word_boundary_guard_ok": True,
        "validator_and_cibrc_guard_ok": True,
        "retriever_alias_and_1500_ok": True,
        "stage1_gate_and_pipeline_ok": True,
        "app_sync_ok": True,
        "prompts_snapshot": {
            "stage1_prompt": _VISUAL_DESCRIPTION_PROMPT,
            "stage2_system_prompt": _SYSTEM_PROMPT,
            "config_llava_max_tokens": LLAVA_MAX_TOKENS,
            "confidence_gate_pct": CONFIDENCE_GATE,
            "crop_aliases": _CROP_ALIASES,
            "condition_aliases": {f"{k[0]}__{k[1]}": v for k, v in _CONDITION_ALIASES.items()},
            "protected_chemicals": _CHEMICAL_PRESERVE,
        },
    }


def mine_eval_bundle() -> Dict[str, Any]:
    """Extract extended metrics, CIs, error propagation, and regulatory audit from the eval bundle."""
    with zipfile.ZipFile(BUNDLE) as z:
        traces = [json.loads(l) for l in z.read("e2e_traces_9cec67fdfd.jsonl").decode("utf-8").splitlines() if l.strip()]
        audit_name = (
            "audit_curated_entries_full.json"
            if "audit_curated_entries_full.json" in z.namelist()
            else "audit_39_entries_full.json"
        )
        a39 = json.loads(z.read(audit_name).decode("utf-8"))
        vision_sum = json.loads(z.read("vision_summary.json").decode("utf-8"))
        ret_sum = json.loads(z.read("retrieval_audit_19923.json").decode("utf-8"))
        prows = list(csv.DictReader(io.TextIOWrapper(z.open("paired_ensemble_predictions.csv"), "utf-8")))

    # 1. Per-stratum outcomes (separating true diseased vs true healthy)
    strata_order = [
        "confident_correct", "low_conf_correct", "low_conf_wrong",
        "wrong_cond_same_crop", "false_healthy", "pest_classes", "wrong_crop",
    ]
    strata_rows = []
    for s in strata_order:
        for is_dis in (True, False):
            sub = [t for t in traces if t["stratum"] == s and t["cnn_true_is_diseased"] == is_dis]
            if not sub:
                continue
            cnn_hlt = sum(1 for t in sub if t["healthy_shortcut_triggered"])
            s1_hlt = sum(1 for t in sub if not t["healthy_shortcut_triggered"] and t["step1_healthy"])
            s1_nl = sum(1 for t in sub if not t["healthy_shortcut_triggered"] and t["step1_no_leaf"])
            s2 = sum(1 for t in sub if not t["healthy_shortcut_triggered"] and not t["step1_healthy"] and not t["step1_no_leaf"])
            cnn_corr = sum(1 for t in sub if t["true_class"] == t["top_class"])
            strata_rows.append({
                "stratum": s,
                "true_status": "diseased" if is_dis else "healthy",
                "n": len(sub),
                "cnn_correct": cnn_corr,
                "cnn_healthy_shortcut": cnn_hlt,
                "stage1_healthy": s1_hlt,
                "stage1_no_leaf": s1_nl,
                "reached_stage2": s2,
            })

    # 2. Two-sided gate sensitivity / specificity by label correctness
    dis_s1 = [t for t in traces if t["cnn_true_is_diseased"] and not t["healthy_shortcut_triggered"]]
    dis_corr_s1 = [t for t in dis_s1 if t["true_class"] == t["top_class"]]
    dis_wrong_s1 = [t for t in dis_s1 if t["true_class"] != t["top_class"]]
    corr_stop = sum(1 for t in dis_corr_s1 if t["step1_healthy"] or t["step1_no_leaf"])
    wrong_stop = sum(1 for t in dis_wrong_s1 if t["step1_healthy"] or t["step1_no_leaf"])

    hlt_all = [t for t in traces if not t["cnn_true_is_diseased"]]
    hlt_s1 = [t for t in hlt_all if not t["healthy_shortcut_triggered"]]
    hlt_s1_stop = sum(1 for t in hlt_s1 if t["step1_healthy"] or t["step1_no_leaf"])
    hlt_s2 = [t for t in hlt_s1 if not t["step1_healthy"] and not t["step1_no_leaf"]]

    # 3. Stage-2 traces & translation reality
    s2_all = [t for t in traces if not t["healthy_shortcut_triggered"] and not t["step1_healthy"] and not t["step1_no_leaf"]]
    trans_attempted = sum(1 for t in traces if t["timings_ms"]["trans"] > 0)
    trans_succeeded = sum(1 for t in traces if t["timings_ms"]["trans"] > 0 and not t["translation_failed"])

    # 4. Wrong-label diseased Stage-2 error propagation (n=21)
    wrong_dis_s2 = [t for t in s2_all if t["cnn_true_is_diseased"] and t["true_class"] != t["top_class"]]
    wrong_dis_summary = {
        "n": len(wrong_dis_s2),
        "wrong_condition_or_crop": sum(1 for t in wrong_dis_s2 if "Healthy" not in t["top_class"]),
        "false_healthy_low_conf": sum(1 for t in wrong_dis_s2 if "Healthy" in t["top_class"]),
        "with_retrieved_lex_chems": sum(1 for t in wrong_dis_s2 if t["r_chems"]),
        "with_advised_lex_chems": sum(1 for t in wrong_dis_s2 if t["a_chems"]),
        "cases": [
            {
                "id": t["id"],
                "stratum": t["stratum"],
                "true_class": t["true_class"],
                "pred_class": t["top_class"],
                "conf_pct": round(t["top_conf"], 1),
                "rag_tier": t["rag_tier"],
                "r_chems": t["r_chems"],
                "a_chems": t["a_chems"],
            }
            for t in wrong_dis_s2
        ],
    }

    # 5. Expanded chemical & CIBRC regulatory scan across traces
    expanded_chem_re = re.compile(
        r"\b(carbendazim(?:\s+50\s+wp)?|mancozeb(?:\s+75\s+wp)?|copper\s+oxychloride|copper\s+hydroxide|"
        r"metalaxyl|propiconazole|tebuconazole|chlorothalonil|captan|myclobutanil|azoxystrobin|"
        r"trifloxystrobin|hexaconazole|abamectin|dimethoate|quinalphos|imidacloprid|thiamethoxam|"
        r"bordeaux(?:\s+mixture)?|tricyclazole|isoprothiolane|fosetyl(?:-al)?|cymoxanil|spiromesifen|"
        r"fenpyroximate|neem\s+oil|indofil(?:\s+m-45)?|sevin|carbaryl|streptomycin|pseudomonas(?:\s+fluorescens)?|"
        r"trichoderma(?:\s+viride)?|bavistin|bevistin|saaf|rogor|malathion|blitox(?:-50)?|thiram|"
        r"ridomil|amistar|amister|benlate|benomyl|dinocap|karathane|karathen|wettable\s+sulphur|"
        r"wettable\s+sulfur|streptocycline|stretocycline|oxytetracycline|agrimycin|plantomycin|"
        r"phosphamidon|dimecron|dimacron|hinosan|caftaf|captafol|tricel|contaf|dithane)\b",
        re.IGNORECASE,
    )
    cibrc_patterns = {
        "dinocap_karathane": (r"\b(dinocap|karathane|karathen)\b", "Banned (S.O. 4294(E), Oct 2023)"),
        "benomyl_benlate": (r"\b(benomyl|benlate)\b", "Banned (S.O. 3951(E), Aug 2018)"),
        "phosphamidon_dimecron": (r"\b(phosphamidon|dimecron|dimacron)\b", "Banned (S.O. 3951(E), Aug 2018)"),
        "streptomycin_tetracycline": (r"\b(streptomycin|streptocycline|stretocycline|oxytetracycline|agrimycin|plantomycin)\b", "Agri use banned/phased out (S.O. 5295(E), Jan 2024)"),
        "captafol_caftaf": (r"\b(captafol|caftaf)\b", "Captafol foliar spray banned (S.O. 569(E))"),
    }

    exp_r_cnt, exp_a_cnt, exp_unsup_cnt = 0, 0, 0
    exp_recalls = []
    exp_unsup_cases = []
    for t in s2_all:
        rc = set(m.lower() for m in expanded_chem_re.findall(t["rag_context"] or ""))
        ac = set(m.lower() for m in expanded_chem_re.findall(t["english_advice"] or ""))
        # Normalize formulation suffixes lightly for set match
        norm = lambda s: re.sub(r"\s+(?:50 wp|75 wp|mixture|m-45|fluorescens|viride)$|-al$|-50$", "", re.sub(r"\s+", " ", s))
        rc_n = {norm(x) for x in rc}
        ac_n = {norm(x) for x in ac}
        if rc_n:
            exp_r_cnt += 1
            exp_recalls.append(len(rc_n & ac_n) / len(rc_n))
        if ac_n:
            exp_a_cnt += 1
        extra = sorted(ac_n - rc_n)
        if extra:
            exp_unsup_cnt += 1
            exp_unsup_cases.append({"id": t["id"], "true": t["true_class"], "pred": t["top_class"], "extra": extra})

    cibrc_hits = {}
    for key, (rx, status) in cibrc_patterns.items():
        pat = re.compile(rx, re.I)
        rag_ids = [t["id"] for t in traces if pat.search(t["rag_context"] or "")]
        adv_ids = [t["id"] for t in s2_all if pat.search(t["english_advice"] or "")]
        cibrc_hits[key] = {"status": status, "retrieved_traces": len(rag_ids), "advised_s2_traces": len(adv_ids), "advised_ids": adv_ids}

    # 6. Liquid spray-dose grounding (g/L, ml/L)
    liq_re = re.compile(r"\b\d+(?:\.\d+)?\s*(?:g|gm|ml)\s*/\s*(?:l|litre|liter)\b", re.I)
    canon_liq = lambda txt: {
        re.sub(r"\s+", "", m.lower()).replace("gm/", "g/").replace("litre", "l").replace("liter", "l")
        for m in liq_re.findall(txt or "")
    }
    liq_recalls = []
    liq_unsup = []
    for t in s2_all:
        rl = canon_liq(t["rag_context"])
        al = canon_liq(t["english_advice"])
        if rl:
            liq_recalls.append(len(rl & al) / len(rl))
        if al - rl:
            liq_unsup.append({"id": t["id"], "extra": sorted(al - rl)})

    # 7. Empty-chemical breakdown (49 of 75)
    no_a = [t for t in s2_all if not t["a_chems"]]
    empty_breakdown = {
        "n_empty_lex_a": len(no_a),
        "r_chems_empty": sum(1 for t in no_a if not t["r_chems"]),
        "r_chems_empty_hallucinated_lex": sum(1 for t in s2_all if not t["r_chems"] and t["a_chems"]),
        "r_chems_nonempty_omitted": sum(1 for t in no_a if t["r_chems"]),
    }

    # 8. Latency distribution & FAISS similarity bins
    s2_lat = sorted(t["timings_ms"]["total"] / 1000.0 for t in s2_all)
    all_lat = sorted(t["timings_ms"]["total"] / 1000.0 for t in traces)

    low_conf = [r for r in prows if float(r["ensemble_conf"]) < 80.0]
    corr_sims = [float(r["faiss_sim"]) for r in low_conf if r["ensemble_pred"] == r["true_idx"]]
    err_sims = [float(r["faiss_sim"]) for r in low_conf if r["ensemble_pred"] != r["true_idx"]]
    sim_bins = []
    for lo, hi in [(0.65, 0.75), (0.75, 0.85), (0.85, 0.90), (0.90, 0.95), (0.95, 1.01)]:
        sub = [r for r in low_conf if lo <= float(r["faiss_sim"]) < hi]
        if sub:
            sim_bins.append({
                "range": f"[{lo:.2f}, {min(hi, 1.0):.2f})",
                "n": len(sub),
                "ensemble_acc_pct": round(sum(1 for r in sub if r["ensemble_pred"] == r["true_idx"]) / len(sub) * 100.0, 2),
                "faiss_acc_pct": round(sum(1 for r in sub if r["faiss_pred"] == r["true_idx"]) / len(sub) * 100.0, 2),
            })

    clean_resnet = json.loads(CLEAN_RESNET.read_text(encoding="utf-8")) if CLEAN_RESNET.exists() else {}

    return {
        "translation_execution_in_151_traces": {
            "trans_attempted": trans_attempted,
            "trans_succeeded": trans_succeeded,
            "english_only_outputs": len(traces) - trans_succeeded,
        },
        "strata_breakdown": strata_rows,
        "two_sided_gate": {
            "diseased_correct_label_reaching_s1": {
                "n": len(dis_corr_s1), "stopped": corr_stop,
                "stop_pct": round(corr_stop / len(dis_corr_s1) * 100.0, 1),
                "wilson_95ci_pct": wilson_ci_pct(corr_stop, len(dis_corr_s1)),
            },
            "diseased_wrong_label_reaching_s1": {
                "n": len(dis_wrong_s1), "stopped": wrong_stop,
                "stop_pct": round(wrong_stop / len(dis_wrong_s1) * 100.0, 1),
                "wilson_95ci_pct": wilson_ci_pct(wrong_stop, len(dis_wrong_s1)),
            },
            "true_healthy_reaching_s2": {
                "total_healthy": len(hlt_all), "reached_s1": len(hlt_s1),
                "stopped_s1": hlt_s1_stop, "reached_s2": len(hlt_s2),
                "pct_total_reaching_s2": round(len(hlt_s2) / len(hlt_all) * 100.0, 1),
                "wilson_95ci_pct": wilson_ci_pct(len(hlt_s2), len(hlt_all)),
                "healthy_receiving_chem_spray": sum(1 for t in hlt_s2 if t["a_chems"]),
            },
        },
        "wrong_label_diseased_s2": wrong_dis_summary,
        "grounding_and_dosages": {
            "orig_lexicon_25_of_26_pct": round(25 / 26 * 100.0, 1),
            "orig_lexicon_25_of_26_ci_pct": wilson_ci_pct(25, 26),
            "empty_chem_breakdown": empty_breakdown,
            "expanded_regex_s2": {
                "with_retrieved_chems": exp_r_cnt,
                "with_advised_chems": exp_a_cnt,
                "mean_recall_given_r_pct": round(statistics.mean(exp_recalls) * 100.0, 1),
                "unsupported_cases_count": exp_unsup_cnt,
                "unsupported_cases": exp_unsup_cases,
            },
            "liquid_dose_s2": {
                "with_retrieved_liquid_doses": len(liq_recalls),
                "mean_recall_pct": round(statistics.mean(liq_recalls) * 100.0, 1),
                "unretrieved_liquid_dose_traces": len(liq_unsup),
                "unretrieved_cases": liq_unsup,
            },
        },
        "cibrc_regulatory_scan": cibrc_hits,
        "latency_seconds": {
            "stage2_n": len(s2_lat),
            "stage2_median": round(quantile(s2_lat, 0.5), 2),
            "stage2_iqr": [round(quantile(s2_lat, 0.25), 2), round(quantile(s2_lat, 0.75), 2)],
            "stage2_mean": round(statistics.mean(s2_lat), 2),
            "stage2_p95": round(quantile(s2_lat, 0.95), 2),
            "all_151_median": round(quantile(all_lat, 0.5), 2),
            "all_151_iqr": [round(quantile(all_lat, 0.25), 2), round(quantile(all_lat, 0.75), 2)],
        },
        "faiss_low_conf_similarity": {
            "n_low_conf": len(low_conf),
            "ens_correct_mean_sim": round(statistics.mean(corr_sims), 4),
            "ens_wrong_mean_sim": round(statistics.mean(err_sims), 4),
            "bins": sim_bins,
        },
        "diagnostic_vision_and_clean_resnet": {
            "diagnostic_ensemble_top1_pct": vision_sum["models"][3]["top1_pct"],
            "diagnostic_ece_15bin": vision_sum["calibration"]["ece_15bin"],
            "diagnostic_brier": vision_sum["calibration"]["brier_score"],
            "clean_resnet50_ce_top1_pct": round(clean_resnet.get("ce_top1", 0.0) * 100.0, 2) if clean_resnet else None,
            "clean_resnet50_ce_macro_f1_pct": round(clean_resnet.get("ce_macro_f1", 0.0) * 100.0, 2) if clean_resnet else None,
            "retrieval_tier_counts": ret_sum["overall_tier_counts"],
        },
        "reproducibility_manifest": {
            "class_names_64": json.loads(CLASS_NAMES_FILE.read_text(encoding="utf-8")),
            "curated_39_entries": [
                {"crop": e["crop"], "condition": e["condition"], "matched_model_class": e["matched_model_class"], "k_chems": e["k_chems"]}
                for e in a39
            ],
            "trace_151_ids": [
                {"id": t["id"], "stratum": t["stratum"], "source": t["source"], "true_class": t["true_class"], "top_class": t["top_class"]}
                for t in traces
            ],
        },
    }


def write_supplement_md(src_res: Dict[str, Any], bundle_res: Dict[str, Any]) -> None:
    gate = bundle_res["two_sided_gate"]
    g = bundle_res["grounding_and_dosages"]
    lat = bundle_res["latency_seconds"]
    prompts = src_res["prompts_snapshot"]

    lines = [
        "# CropQuery Reproducibility & Extended Local Audit Supplement",
        "",
        "Generated locally by [`scripts/local_audit_and_supplement.py`](../scripts/local_audit_and_supplement.py) from `src/`, `data/class_names.json`, `results/vision_clean_resnet_v1/summary.json`, and `cropquery_system_eval_bundle.zip`.",
        "",
        "## 1. Code Provenance & Offline Verification of `src/` Fixes",
        "- **Evaluated runtime snapshot (Stages 2–4):** pre-patch `src/` (`6aab380` on `nihal`) — `MAX_CHUNK_CHARS=400`, sequential placeholder restore, raw query intent routing, duplicate validator in batch mode, and unguarded Stage-1 exits.",
        "- **Patched codebase (`60a2429` + Tier 1 updates):**",
        f"  - AST syntax check passed on all `{src_res['ast_files_checked']}` files in `src/`.",
        f"  - Language parity: `config.LANGUAGE_CODES` aligned with `translator._GOOGLE_LANG_CODES` (`{src_res['language_codes_aligned']}` non-English Indian languages including Urdu + English).",
        f"  - Chemical masking (`_CHEMICAL_PRESERVE`, `{src_res['chemical_preserve_count']}` entries, word-boundary guarded): `{src_res['pair_failures']}/{src_res['pairs_tested']}` pair failures, `{src_res['triple_failures']}/{src_res['triples_tested']}` triple failures, full `{src_res['chemical_preserve_count']}`-entry string round-trip passed.",
        "  - `_validate_advice` verified offline for word-boundary fungicide matching, `[Safety Check]` idempotency, and `[Regulatory Check]` CIBRC flags (e.g., Dinocap/Karathane `S.O. 4294(E)`).",
        "  - `CropRetriever` verified offline for `MAX_CHUNK_CHARS=1500` retention and taxonomy aliases (`Bell_Pepper__Bacterial_Spot` → `pepper`, `Coffee__Rust` → `leaf rust`).",
        "  - `CropQueryPipeline.run` and `app.rerun_with_confirmed` verified offline with mocked dependencies.",
        "",
        "## 2. Extended Findings Mined from `cropquery_system_eval_bundle.zip` (Zero Extra GPU Compute)",
        "",
        "### A. Translation Reality in the 151-Image Trace",
        f"- Translation attempted: `{bundle_res['translation_execution_in_151_traces']['trans_attempted']}/151` (`traces 0–1`); succeeded: **`{bundle_res['translation_execution_in_151_traces']['trans_succeeded']}/151`** (`GoogleTranslator` HTTP 429 fallback returned verbatim English).",
        "",
        "### B. Full Stratum Breakdown & Two-Sided Stage-1 Gate (`n = 151`)",
        "| Stratum | True Status | n | CNN Correct | CNN Healthy Shortcut | Stage-1 Healthy | Stage-1 No-Leaf | Reached Stage 2 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in bundle_res["strata_breakdown"]:
        lines.append(
            f"| `{r['stratum']}` | {r['true_status']} | {r['n']} | {r['cnn_correct']} | "
            f"{r['cnn_healthy_shortcut']} | {r['stage1_healthy']} | {r['stage1_no_leaf']} | {r['reached_stage2']} |"
        )
    lines += [
        "",
        f"- **Diseased leaves reaching Stage 1 (`n = 110`):** stopped `{gate['diseased_correct_label_reaching_s1']['stopped']}/{gate['diseased_correct_label_reaching_s1']['n']}` (**{gate['diseased_correct_label_reaching_s1']['stop_pct']}%**, 95% Wilson CI `{gate['diseased_correct_label_reaching_s1']['wilson_95ci_pct']}`) when CNN label was correct vs. `{gate['diseased_wrong_label_reaching_s1']['stopped']}/{gate['diseased_wrong_label_reaching_s1']['n']}` (**{gate['diseased_wrong_label_reaching_s1']['stop_pct']}%**, CI `{gate['diseased_wrong_label_reaching_s1']['wilson_95ci_pct']}`) when CNN label was wrong.",
        f"- **True-healthy leaves (`n = 34`):** `{gate['true_healthy_reaching_s2']['reached_s2']}/{gate['true_healthy_reaching_s2']['total_healthy']}` (**{gate['true_healthy_reaching_s2']['pct_total_reaching_s2']}%**, CI `{gate['true_healthy_reaching_s2']['wilson_95ci_pct']}`) reached Stage 2 (`{gate['true_healthy_reaching_s2']['healthy_receiving_chem_spray']}` emitted chemical spray recommendations).",
        f"- **Wrong-label diseased traces reaching Stage 2 (`n = {bundle_res['wrong_label_diseased_s2']['n']}`):** `{bundle_res['wrong_label_diseased_s2']['wrong_condition_or_crop']}` wrong-condition/crop and `{bundle_res['wrong_label_diseased_s2']['false_healthy_low_conf']}` low-confidence false-healthy (`{bundle_res['wrong_label_diseased_s2']['with_advised_lex_chems']}` emitted lexicon chemicals).",
        "",
        "### C. Grounding, Expanded Trade-Name Scan, CIBRC Regulatory Hits & Dosages (`n = 75` Stage 2)",
        f"- Original regex (`32` patterns / `29` stems): `25/26` (**{g['orig_lexicon_25_of_26_pct']}%**, 95% Wilson CI `{g['orig_lexicon_25_of_26_ci_pct']}`). Of `49` empty answers, `{g['empty_chem_breakdown']['r_chems_empty']}` had `0` retrieved lexicon chemicals (`{g['empty_chem_breakdown']['r_chems_empty_hallucinated_lex']}` hallucinated lexicon chemicals); `{g['empty_chem_breakdown']['r_chems_nonempty_omitted']}` omitted retrieved chemicals.",
        f"- Expanded chemical/trade-name scan (including `bavistin`, `saaf`, `rogor`, `karathane`, `dinocap`, `benlate`, `streptocycline`, etc.): `{g['expanded_regex_s2']['with_advised_chems']}` traces named chemicals (`{g['expanded_regex_s2']['with_retrieved_chems']}` had retrieved matches; mean recall `{g['expanded_regex_s2']['mean_recall_given_r_pct']}%`; `{g['expanded_regex_s2']['unsupported_cases_count']}` unsupported trace).",
        f"- **Liquid spray-dose grounding (`g/L`, `ml/L`):** `{g['liquid_dose_s2']['mean_recall_pct']}%` mean recall (`n = {g['liquid_dose_s2']['with_retrieved_liquid_doses']}`); `{g['liquid_dose_s2']['unretrieved_liquid_dose_traces']}/75` emitted unretrieved liquid rates.",
        "- **CIBRC regulatory screening across traces (`151` retrieved / `75` Stage-2 advice):**",
    ]
    for k, v in bundle_res["cibrc_regulatory_scan"].items():
        lines.append(f"  - `{k}` ({v['status']}): retrieved in `{v['retrieved_traces']}` traces, advised in `{v['advised_s2_traces']}` Stage-2 traces (`{v['advised_ids']}`).")

    lines += [
        "",
        "### D. Latency Distribution, FAISS Similarity & Clean Single-Backbone Reference",
        f"- Stage-2 total latency (`n = {lat['stage2_n']}`): median **`{lat['stage2_median']} s`**, IQR **`{lat['stage2_iqr']} s`**, mean `{lat['stage2_mean']} s`, p95 `{lat['stage2_p95']} s` (all 151 traces: median `{lat['all_151_median']} s`, IQR `{lat['all_151_iqr']} s`).",
        f"- Clean held-out single-backbone ResNet50 CE baseline (`results/vision_clean_resnet_v1/summary.json`, `n = 19,923`): Top-1 **`{bundle_res['diagnostic_vision_and_clean_resnet']['clean_resnet50_ce_top1_pct']}%`**, Macro-F1 **`{bundle_res['diagnostic_vision_and_clean_resnet']['clean_resnet50_ce_macro_f1_pct']}%`**.",
        "",
        "## 3. Reproducibility Reference (Prompts, Decoding, Class Taxonomy & Trace IDs)",
        f"- **Stage 1 / Stage 2 decoding:** `do_sample=False`, `repetition_penalty=1.15`, Stage 1 `max_new_tokens=130`; Stage 2 `max_new_tokens=384` in `notebooks/cropquery-system-eval.ipynb` (`src/config.py` `LLAVA_MAX_TOKENS={prompts['config_llava_max_tokens']}`).",
        "- **Stage 1 Prompt (`_VISUAL_DESCRIPTION_PROMPT`):**",
        "```text",
        prompts["stage1_prompt"],
        "```",
        "- **Stage 2 System Prompt (`_SYSTEM_PROMPT`):**",
        "```text",
        prompts["stage2_system_prompt"],
        "```",
        "- **64 Classes, `_CHEMICAL_PRESERVE`, `39` Curated Entries & `151` Trace IDs:** stored verbatim in `results/local_audit_summary.json`.",
    ]
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    src_res = run_offline_src_tests()
    bundle_res = mine_eval_bundle()
    payload = {"offline_src_verification": src_res, "bundle_audit": bundle_res}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_supplement_md(src_res, bundle_res)

    print("=== OFFLINE SRC VERIFICATION PASS ===")
    print(json.dumps({k: v for k, v in src_res.items() if k != "prompts_snapshot"}, indent=2))
    print("\n=== BUNDLE AUDIT HIGHLIGHTS ===")
    print(json.dumps({k: v for k, v in bundle_res.items() if k != "reproducibility_manifest"}, indent=2))


if __name__ == "__main__":
    main()
