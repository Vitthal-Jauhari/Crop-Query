"""
CropQuery — Gradio Demo
"""
import sys
sys.path.insert(0, "/kaggle/working")

import os
import gradio as gr
from PIL import Image
from typing import Optional

try:
    from cropquery import CropQueryPipeline
    from cropquery.config import CONFIDENCE_GATE
    from cropquery.vision import is_confident_prediction
    from cropquery.translator import IndicTranslator
    from cropquery.pipeline import _protect_chemicals, _restore_chemicals
    from cropquery.advisor import _ensure_closing_note, _clean_jargon, _validate_advice, _strip_hallucinated_footers
except ImportError:
    from .pipeline import CropQueryPipeline, _protect_chemicals, _restore_chemicals
    from .config import CONFIDENCE_GATE
    from .vision import is_confident_prediction
    from .translator import IndicTranslator
    from .advisor import _ensure_closing_note, _clean_jargon, _validate_advice, _strip_hallucinated_footers

# pipeline is None until init() is called from the notebook.
# This prevents a second model load when Cell 11 does 'from cropquery.app import demo'.
pipeline: "Optional[CropQueryPipeline]" = None
LANGUAGES = IndicTranslator.available_languages()


def init(p: "CropQueryPipeline") -> None:
    """
    Bind an already-loaded pipeline to this module.
    Must be called from the notebook before demo.launch():

        from cropquery.app import demo, init
        init(pipeline)   # pipeline was loaded in Cell 6
        demo.queue()
        demo.launch(...)

    Raises RuntimeError if called when a pipeline is already bound,
    so a double-init (and accidental second GPU load) is caught early.
    """
    global pipeline
    if pipeline is not None:
        raise RuntimeError(
            "[app.init] Pipeline already initialised. "
            "Call init() exactly once per session."
        )
    pipeline = p
    print(f"[app] Pipeline bound — advisor={'loaded' if p.advisor else 'skipped'}")


def _confidence_bar(cls: str, conf: float) -> str:
    crop, cond = cls.split("__", 1) if "__" in cls else ("Unknown", cls)
    label  = f"{crop.replace('_', ' ')} — {cond.replace('_', ' ')}"
    colour = "#2e7d32" if conf >= CONFIDENCE_GATE else "#f57c00" if conf >= 50 else "#c62828"
    return (
        f"<div style='margin-bottom:10px'>"
        f"<div style='font-weight:600;margin-bottom:3px'>{label} "
        f"<span style='color:#888;font-size:13px'>({conf:.1f}%)</span></div>"
        f"<div style='background:#e0e0e0;border-radius:4px;height:8px;width:100%'>"
        f"<div style='background:{colour};border-radius:4px;height:8px;"
        f"width:{min(conf,100):.0f}%'></div></div></div>"
    )


def run_cropquery(
    image: Optional[Image.Image],
    farmer_question: str,
    target_language: str,
    confirmed_class: Optional[str],
    lat: Optional[float] = None,
    lon: Optional[float] = None,
):
    if image is None:
        yield (
            "<p style='color:#888'>Upload an image to start.</p>",
            "", gr.update(visible=False),
            gr.update(choices=[], value=None),
            "", gr.update(visible=False),
            [],
        )
        return

    # Step 1: Vision
    preds, img_tensor = pipeline.vision.predict(image)
    resnet_hint, used_faiss, faiss_sim = pipeline.vision.gate(preds, img_tensor)

    is_high = is_confident_prediction(preds)
    badge = (
        "<span style='background:#2e7d32;color:white;padding:2px 8px;"
        "border-radius:4px;font-size:12px'>HIGH CONFIDENCE</span>"
        if is_high else
        "<span style='background:#f57c00;color:white;padding:2px 8px;"
        "border-radius:4px;font-size:12px'>LOW CONFIDENCE</span>"
    )
    bars_html    = "".join(_confidence_bar(cls, conf) for cls, conf in preds)
    disease_html = f"<div>{badge}"

    if used_faiss and faiss_sim is not None:
        disease_html += (
            f" <span style='background:#5c6bc0;color:white;padding:2px 8px;"
            f"border-radius:4px;font-size:12px'>"
            f"⚡ FAISS k-NN fallback (sim={faiss_sim:.2f})</span>"
        )
    disease_html += f"</div><br>{bars_html}"

    dropdown_choices = [f"{cls} ({conf:.0f}%)" for cls, conf in preds]

    # ── Low-confidence gate ───────────────────────────────────────────
    # Yield the confidence panel with a prompt, then STOP.
    # Advice is only generated after the farmer confirms via confirm_btn
    # → rerun_with_confirmed(). This prevents streaming unverified advice.
    if not is_high:
        yield (
            disease_html,
            "⚠️ Low confidence — please select the correct disease "
            "above and press ✅ Confirm to get advice.",
            gr.update(visible=True),
            gr.update(choices=dropdown_choices, value=dropdown_choices[0] if dropdown_choices else None),
            "", gr.update(visible=False),
            preds,
        )
        return

    yield (
        disease_html, "⏳ Generating advice...",
        gr.update(visible=False),
        gr.update(choices=dropdown_choices, value=dropdown_choices[0] if dropdown_choices else None),
        "", gr.update(visible=False),
        preds,
    )

    # Step 2: Context (only when client supplies lat/lon)
    try:
        weather_ctx  = pipeline.context_fetcher.get_weather(lat=lat, lon=lon) or None
        location_ctx = pipeline.context_fetcher.get_location(lat=lat, lon=lon) or None
    except Exception:
        weather_ctx = location_ctx = None

    # Use confirmed_class if farmer selected one
    if confirmed_class:
        top_class   = confirmed_class.split(" (")[0]
        resnet_hint = top_class
    else:
        top_class = preds[0][0] if preds else None
    top_conf = next((c for cls, c in preds if cls == top_class), preds[0][1] if preds else None)

    # Translate question to English for retrieval quality
    # (farmer may type in Hindi, Telugu, etc. — FAISS/ChromaDB index is English)
    english_question = pipeline.translator.to_english(farmer_question) if farmer_question else farmer_question

    # Step 3: RAG
    chunks      = pipeline.retriever.retrieve(top_class, english_question or "What should I do?")
    rag_context = pipeline.retriever.build_rag_context(chunks)

    # Step 4: Stream VLM (Qwen3-VL-8B)
    try:
        streamer = pipeline.advisor.generate_streaming(
            image=image, rag_context=rag_context,
            farmer_question=english_question or "What should I do?",
            resnet_hint=resnet_hint,
            confidence=top_conf,
            weather_ctx=weather_ctx, location_ctx=location_ctx,
            predictions=preds,
        )
        advice = ""
        for token in streamer:
            advice += token
            yield (
                disease_html, advice,
                gr.update(visible=not is_high),
                gr.update(choices=dropdown_choices, value=dropdown_choices[0] if dropdown_choices else None),
                "", gr.update(visible=False),
                preds,
            )
    except Exception as e:
        advice = f"[Generation error: {e}]"
        yield (
            disease_html, advice,
            gr.update(visible=not is_high),
            gr.update(choices=dropdown_choices, value=dropdown_choices[0] if dropdown_choices else None),
            "", gr.update(visible=False),
            preds,
        )

    # Step 5: Strip hallucinated footers, clean jargon, validate, and translate
    advice = _ensure_closing_note(_clean_jargon(_strip_hallucinated_footers(advice)))
    advice = _validate_advice(advice, resnet_hint)

    # FIXED: wrap translate() with _protect_chemicals/_restore_chemicals, same as
    # pipeline.run() already does — GoogleTranslator can otherwise mangle chemical
    # names or dosage strings (e.g. "2 ml/L") when translating into Hindi/Telugu/etc.
    if target_language != "English":
        protected, placeholders = _protect_chemicals(advice)
        advice = _restore_chemicals(
            pipeline.translator.translate(protected, target_language), placeholders
        )

    irrigation_text = ""
    try:
        irrigation_text = pipeline.context_fetcher.get_irrigation_advice(
            crop=top_class.split("__")[0].replace("_", " ") if top_class else None,
            weather_ctx=weather_ctx,
        )
        if target_language != "English" and irrigation_text:
            protected_irr, irr_placeholders = _protect_chemicals(irrigation_text)
            irrigation_text = _restore_chemicals(
                pipeline.translator.translate(protected_irr, target_language), irr_placeholders
            )
    except Exception:
        pass

    yield (
        disease_html, advice,
        gr.update(visible=not is_high),
        gr.update(choices=dropdown_choices, value=dropdown_choices[0] if dropdown_choices else None),
        irrigation_text, gr.update(visible=bool(irrigation_text)),
        preds,
    )


def rerun_with_confirmed(
    image: Optional[Image.Image],
    farmer_question: str,
    target_language: str,
    confirmed_choice: str,
    preds_state: Optional[list] = None,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
):
    if image is None or not confirmed_choice:
        return "", "", gr.update(visible=False)
    confirmed_class = confirmed_choice.split(" (")[0]
    preds_list = preds_state or []
    confirmed_conf = next((c for cls, c in preds_list if cls == confirmed_class), None)
    if confirmed_conf is None and "(" in confirmed_choice and "%" in confirmed_choice:
        try:
            confirmed_conf = float(confirmed_choice.rsplit("(", 1)[1].split("%")[0])
        except ValueError:
            confirmed_conf = None

    try:
        weather_ctx  = pipeline.context_fetcher.get_weather(lat=lat, lon=lon) or None
        location_ctx = pipeline.context_fetcher.get_location(lat=lat, lon=lon) or None
    except Exception:
        weather_ctx = location_ctx = None

    # Translate question to English for retrieval quality
    english_question = pipeline.translator.to_english(farmer_question) if farmer_question else farmer_question

    rag_chunks  = pipeline.retriever.retrieve(confirmed_class, english_question or farmer_question)
    rag_context = pipeline.retriever.build_rag_context(rag_chunks)
    if pipeline.advisor:
        advice = pipeline.advisor.generate(
            image=image, rag_context=rag_context,
            farmer_question=english_question or farmer_question,
            resnet_hint=confirmed_class,
            confidence=confirmed_conf,
            weather_ctx=weather_ctx, location_ctx=location_ctx,
            predictions=preds_list or None,
        )
    else:
        advice = _validate_advice(
            _clean_jargon(_strip_hallucinated_footers(f"[RAG-only]\n\n{rag_context}")), confirmed_class
        )
    if target_language != "English":
        protected, placeholders = _protect_chemicals(advice)
        advice = _clean_jargon(
            _restore_chemicals(
                pipeline.translator.translate(protected, target_language), placeholders
            )
        )

    irrigation_text = ""
    try:
        irrigation_text = pipeline.context_fetcher.get_irrigation_advice(
            crop=confirmed_class.split("__")[0].replace("_", " "),
            weather_ctx=weather_ctx,
        )
        if target_language != "English" and irrigation_text:
            protected_irr, irr_placeholders = _protect_chemicals(irrigation_text)
            irrigation_text = _restore_chemicals(
                pipeline.translator.translate(protected_irr, target_language), irr_placeholders
            )
    except Exception:
        pass

    return advice, irrigation_text, gr.update(visible=bool(irrigation_text))


CSS = """
#title        { text-align: center; }
#disease-panel{ border: 1px solid #e0e0e0; border-radius: 8px; padding: 16px; }
#advice-panel { background: #f9fbe7; border-radius: 8px; padding: 16px; min-height: 200px; }
#low-conf-box { background: #fff3e0; border: 1px solid #f57c00; border-radius: 8px; padding: 16px; }
"""

with gr.Blocks(css=CSS, title="CropQuery") as demo:
    gr.HTML("""
    <div id='title'>
        <h1>🌾 CropQuery</h1>
        <p style='color:#555'>AI-Powered Crop Disease Detection & Farmer Advisory · Multilingual</p>
    </div>
    """)
    with gr.Row():
        with gr.Column(scale=1):
            image_input     = gr.Image(type="pil", label="📷 Upload leaf / crop image", height=300)
            question_input  = gr.Textbox(
                label="❓ Your question (optional)",
                placeholder="What spray should I use? / कौन सी दवाई लगाएं?",
                lines=2,
            )
            language_dropdown = gr.Dropdown(choices=LANGUAGES, value="Hindi", label="🌐 Output Language")
            with gr.Accordion("📍 Farm Coordinates (optional, for local weather)", open=False):
                with gr.Row():
                    lat_input = gr.Number(label="Latitude", value=None, precision=4)
                    lon_input = gr.Number(label="Longitude", value=None, precision=4)
            run_btn         = gr.Button("🔍 Analyse", variant="primary", size="lg")
        with gr.Column(scale=2):
            preds_state     = gr.State([])
            disease_panel   = gr.HTML(
                value="<p style='color:#888'>Upload an image to start.</p>",
                elem_id="disease-panel",
            )
            with gr.Group(visible=False, elem_id="low-conf-box") as low_conf_panel:
                gr.Markdown("⚠️ **Low confidence** — please confirm which disease this looks like:")
                confirm_dropdown = gr.Dropdown(choices=[], label="Select the correct disease", interactive=True)
                confirm_btn      = gr.Button("✅ Confirm and get advice", variant="secondary")
            advice_output    = gr.Textbox(
                label="📋 Advice", lines=8, elem_id="advice-panel", show_copy_button=True
            )
            with gr.Group(visible=False) as irrigation_group:
                irrigation_output = gr.Textbox(label="💧 Irrigation Advisory", lines=3)

    run_btn.click(
        fn=run_cropquery,
        inputs=[image_input, question_input, language_dropdown, confirm_dropdown, lat_input, lon_input],
        outputs=[disease_panel, advice_output, low_conf_panel, confirm_dropdown, irrigation_output, irrigation_group, preds_state],
    )
    confirm_btn.click(
        fn=rerun_with_confirmed,
        inputs=[image_input, question_input, language_dropdown, confirm_dropdown, preds_state, lat_input, lon_input],
        outputs=[advice_output, irrigation_output, irrigation_group],
    )

    _example_candidates = [
        ["examples/tomato_late_blight.jpg", "What spray should I use?", "Hindi"],
        ["examples/wheat_rust.jpg",         "How serious is this?",     "Telugu"],
        ["examples/corn_gray_leaf.jpg",     "",                          "English"],
    ]
    _examples = [e for e in _example_candidates if os.path.exists(e[0])]
    if _examples:
        gr.Examples(examples=_examples, inputs=[image_input, question_input, language_dropdown])

    gr.HTML("""
    <div style='text-align:center;color:#888;margin-top:16px;font-size:12px'>
        Ensemble Vision · Qwen3-VL-8B · ChromaDB RAG · Google Translate
    </div>
    """)

if __name__ == "__main__":
    demo.queue()
    demo.launch(share=True, server_port=7860, show_error=True)