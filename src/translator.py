"""
CropQuery — Multilingual Translation
Uses Google Cloud Translation API v2 when GOOGLE_TRANSLATE_API_KEY is set,
falling back to deep-translator (GoogleTranslator) otherwise.
"""
import html
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional

_GOOGLE_TRANSLATE_V2_URL = "https://translation.googleapis.com/language/translate/v2"

_GOOGLE_LANG_CODES = {
    "Hindi":     "hi",
    "Tamil":     "ta",
    "Telugu":    "te",
    "Kannada":   "kn",
    "Malayalam": "ml",
    "Bengali":   "bn",
    "Marathi":   "mr",
    "Gujarati":  "gu",
    "Punjabi":   "pa",
    "Odia":      "or",
    "Urdu":      "ur",
}


class IndicTranslator:
    """
    Wraps Google Cloud Translation v2 (when GOOGLE_TRANSLATE_API_KEY is configured)
    with deep-translator (GoogleTranslator) fallback for English <-> Indian languages.
    """

    def __init__(self, model_id: str = None, api_key: Optional[str] = None):
        self._loaded: Optional[bool] = None
        self._translator_cls = None
        self._api_key: Optional[str] = api_key

    def _get_api_key(self) -> Optional[str]:
        return self._api_key or os.environ.get("GOOGLE_TRANSLATE_API_KEY") or None

    def _translate_via_api(self, text: str, source: str, target: str) -> str:
        key = self._get_api_key()
        payload = {"q": text, "target": target, "format": "text"}
        if source and source != "auto":
            payload["source"] = source
        url = f"{_GOOGLE_TRANSLATE_V2_URL}?{urllib.parse.urlencode({'key': key})}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"Google Cloud Translate HTTP {exc.code}: {detail}") from exc
        translated = data["data"]["translations"][0]["translatedText"]
        return html.unescape(translated)

    def _call_backend(self, text: str, source: str, target: str) -> str:
        """Translate a single segment via Cloud API v2 if keyed, else deep-translator."""
        if self._get_api_key():
            return self._translate_via_api(text, source=source, target=target)
        self._load()
        if self._loaded is False:
            raise RuntimeError("deep-translator is not installed and GOOGLE_TRANSLATE_API_KEY is unset")
        res = self._translator_cls(source=source, target=target).translate(text)
        if not res:
            raise RuntimeError("empty translation from deep-translator")
        return res

    def _load(self):
        if self._get_api_key():
            self._loaded = True
            return
        if self._loaded is not None:
            return
        try:
            from deep_translator import GoogleTranslator
            self._translator_cls = GoogleTranslator
            self._loaded = True
            print("[Trans] deep-translator (GoogleTranslator) ready.")
        except ImportError:
            print("[Trans] WARNING: deep-translator not installed. pip install deep-translator")
            self._loaded = False

    def translate(
        self,
        text: str,
        target_language: str = "Hindi",
        src_lang: str = "eng_Latn",
    ) -> str:
        google_code = _GOOGLE_LANG_CODES.get(target_language)
        if google_code is None:
            return text  # English — no translation needed
        self._load()
        if self._loaded is False:
            return text
        try:
            if len(text) <= 4500:
                return self._call_backend(text, source="en", target=google_code) or text
            return self._translate_chunked(text, google_code)
        except Exception as e:
            print(f"[Trans] Translation failed: {e} — returning English")
            return text

    def _translate_chunked(self, text: str, google_code: str) -> str:
        chunks = text.split("\n\n")
        translated = []
        for chunk in chunks:
            try:
                translated.append(
                    self._call_backend(chunk, source="en", target=google_code) if chunk.strip() else chunk
                )
            except Exception:
                translated.append(chunk)
        return "\n\n".join(translated)

    def to_english(self, text: str) -> str:
        """
        Translate any Indian-language question to English before RAG retrieval.
        Uses auto-detection on Cloud API v2 or GoogleTranslator.
        Returns text unchanged if already English or if translation fails.
        """
        if not text or not text.strip():
            return text
        self._load()
        if self._loaded is False:
            return text
        try:
            result = self._call_backend(text, source="auto", target="en")
            print(f"[Trans] Question translated to English: {result[:80]}")
            return result or text
        except Exception as e:
            print(f"[Trans] to_english failed: {e} — using original")
            return text

    @staticmethod
    def available_languages() -> list:
        return ["English"] + list(_GOOGLE_LANG_CODES.keys())

    @staticmethod
    def language_code(display_name: str) -> Optional[str]:
        return _GOOGLE_LANG_CODES.get(display_name)
