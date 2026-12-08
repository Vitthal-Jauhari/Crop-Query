from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from PIL import Image
import re

from .config import CONFIDENCE_GATE, BACKBONE_DEVICE
from .vision import is_confident_prediction

_CHEMICAL_PRESERVE = [
    "Carbendazim 50 WP", "Carbendazim", "Mancozeb 75 WP", "Mancozeb",
    "Copper Oxychloride", "Copper Hydroxide", "Metalaxyl", "Propiconazole",
    "Tebuconazole", "Chlorothalonil", "Captan", "Myclobutanil", "Azoxystrobin",
    "Trifloxystrobin", "Hexaconazole", "Abamectin", "Dimethoate", "Quinalphos",
    "Imidacloprid", "Thiamethoxam", "Bordeaux mixture", "Tricyclazole",
    "Isoprothiolane", "Fosetyl-Al", "Cymoxanil", "Spiromesifen",
    "Indofil M-45", "Indofil", "Neem oil", "Streptomycin",
    "Pseudomonas fluorescens", "Pseudomonas", "Trichoderma viride", "Trichoderma",
    "Fenpyroximate", "Carbaryl", "Sevin", "Thiram", "Bavistin",
    "Blitox-50", "Blitox", "Ridomil", "Amistar", "Amister",
    "Benlate", "Benomyl", "Streptocycline", "Oxytetracycline",
    "Karathane", "Karathen", "Dinocap", "Phosphamidon", "Dimecron",
    "Phosphamidon", "Dimecron", "Dimacron", "Rogor", "Saaf", "Malathion",
    "Wettable Sulphur", "Wettable Sulfur", "Difenoconazole", "Iprodione",
    "Potassium bicarbonate", "Calcium nitrate",
]
_CHEMICAL_PRESERVE.sort(key=len, reverse=True)

def _protect_chemicals(text: str):
    placeholders = {}
    for i, name in enumerate(_CHEMICAL_PRESERVE):
        key = f"CHEM_{i}"
        pattern = re.compile(r"\b" + re.escape(name) + r"\b", re.IGNORECASE)
        match = pattern.search(text)
        if match:
            placeholders[key] = match.group(0)
            text = pattern.sub(key, text)
    return text, placeholders

def _restore_chemicals(text: str, placeholders: dict) -> str:
    """Restore CHEM_<i> tokens longest-first so CHEM_1 never overwrites CHEM_10..19."""
    for key, original in sorted(placeholders.items(), key=lambda kv: (-len(kv[0]), kv[0])):
        text = text.replace(key, original)
    return text


@dataclass
class CropQueryResult:
    predictions:       List[Tuple[str, float]] = field(default_factory=list)
    resnet_hint:       Optional[str]           = None
    used_faiss:        bool                    = False
    faiss_similarity:  Optional[float]         = None
    rag_chunks:        list                    = field(default_factory=list)
    visual_severity:   Optional[str]           = None
    weather_ctx:       Optional[dict]          = None
    location_ctx:      Optional[dict]          = None
    irrigation_advice: str                     = ""
    english_advice:    str                     = ""
    translated_advice: str                     = ""
    target_language:   str                     = "English"

    @property
    def top_class(self) -> Optional[str]:
        return self.predictions[0][0] if self.predictions else None

    @property
    def top_confidence(self) -> Optional[float]:
        return self.predictions[0][1] if self.predictions else None

    @property
    def is_high_confidence(self) -> bool:
        return is_confident_prediction(self.predictions)

    @property
    def advice(self) -> str:
        return self.translated_advice or self.english_advice


class CropQueryPipeline:

    def __init__(self, skip_llava: bool = False, skip_vlm: Optional[bool] = None):
        from .vision          import CropVisionModel
        from .retriever       import CropRetriever
        from .translator      import IndicTranslator
        from .context_fetcher import ContextFetcher

        skip_advisor = skip_llava if skip_vlm is None else skip_vlm
        print("[Pipeline] Initialising CropQuery...")
        self.vision          = CropVisionModel(device=BACKBONE_DEVICE)
        self.retriever       = CropRetriever()
        self.translator      = IndicTranslator()
        self.context_fetcher = ContextFetcher()
        self.advisor         = None

        if not skip_advisor:
            from .advisor import Qwen3VLAdvisor
            self.advisor = Qwen3VLAdvisor()

        print("[Pipeline] Ready.")

    def run(
        self,
        image: Image.Image,
        farmer_question: str = "What should I do?",
        target_language: str = "Hindi",
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        ip_address: Optional[str] = None,
    ) -> CropQueryResult:
        result = CropQueryResult(target_language=target_language)

        # Step 1: Vision — unpack tuple (FIXED: no _last_tensor side-channel)
        result.predictions, img_tensor = self.vision.predict(image)
        result.resnet_hint, result.used_faiss, result.faiss_similarity = \
            self.vision.gate(result.predictions, img_tensor)

        # Step 1.5: Healthy short-circuit — skip advisor entirely if high-confidence healthy
        if result.resnet_hint and "Healthy" in result.resnet_hint and result.is_high_confidence:
            from .advisor import _HEALTHY_RESPONSE
            result.visual_severity = "0%"
            result.english_advice = _HEALTHY_RESPONSE
            if target_language != "English":
                result.translated_advice = self.translator.translate(_HEALTHY_RESPONSE, target_language)
            return result

        # Step 2: Context (explicit lat/lon or automatic IP geolocation)
        try:
            result.weather_ctx  = self.context_fetcher.get_weather(lat=lat, lon=lon, ip_address=ip_address) or None
            result.location_ctx = self.context_fetcher.get_location(lat=lat, lon=lon, ip_address=ip_address) or None
        except Exception as e:
            print(f"[Pipeline] Context fetch failed (non-fatal): {e}")

        # Step 3: Irrigation
        try:
            result.irrigation_advice = self.context_fetcher.get_irrigation_advice(
                crop=(result.top_class.split("__")[0].replace("_", " ")
                      if result.top_class else None),
                weather_ctx=result.weather_ctx,
            )
        except Exception as e:
            print(f"[Pipeline] Irrigation advisory failed (non-fatal): {e}")

        # Translate farmer's question to English for RAG retrieval quality
        english_question = (
            self.translator.to_english(farmer_question) if farmer_question else farmer_question
        )

        # Step 4: RAG — FIXED: use english_question, not raw farmer_question
        result.rag_chunks = self.retriever.retrieve(
            predicted_class=result.top_class,
            farmer_question=english_question,
        )
        rag_context = self.retriever.build_rag_context(result.rag_chunks)

        # Step 5: VLM Advisory (Qwen3-VL-8B)
        if self.advisor:
            result.english_advice = self.advisor.generate(
                image=image, rag_context=rag_context,
                farmer_question=english_question or farmer_question,
                resnet_hint=result.resnet_hint,
                confidence=result.top_confidence,
                weather_ctx=result.weather_ctx,
                location_ctx=result.location_ctx,
                predictions=result.predictions,
            )
            result.visual_severity = getattr(self.advisor, "last_visual_severity", None)
        else:
            result.english_advice = (
                f"[RAG-only mode]\n\nTop prediction: "
                f"{result.top_class} ({result.top_confidence:.1f}%)\n\n"
                + rag_context
            )

        # Step 6: Validation (RAG-only path; advisor.generate() already validates) + Translation
        # Validation must happen on the English text (pest/fungicide check relies
        # on English keyword matching), then translate the validated text.
        from .advisor import _clean_jargon, _validate_advice

        if not self.advisor:
            result.english_advice = _validate_advice(
                result.english_advice, result.top_class
            )

        if target_language != "English":
            protected, placeholders = _protect_chemicals(result.english_advice)
            translated = self.translator.translate(protected, target_language)
            result.translated_advice = _clean_jargon(
                _restore_chemicals(translated, placeholders)
            )

        return result