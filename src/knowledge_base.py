"""
CropQuery — Knowledge Base Builder
"""
import os, re, json
from typing import List, Dict, Any, Optional

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from .config import CHROMA_DIR, COLLECTION_NAME, EMBED_MODEL, HF_KISAN_DATASET, HF_AGROBENCH_DATASET

_KISAN_QUESTION_COLS = ["question","questions","Question","Questions","query","Query","farmer_query","input","text"]
_KISAN_ANSWER_COLS   = ["answer","answers","Answer","Answers","expert_answer","response","Response","output","label"]

def _get_col(row: dict, candidates: list) -> str:
    for key in candidates:
        val = row.get(key)
        if val and str(val).strip():
            return str(val).strip()
    return ""


def _normalize_label(s) -> str:
    """
    Must exactly match _normalize_label() in retriever.py — this is what lets
    an $eq metadata filter succeed regardless of the casing/spacing/underscores
    used in the source dataset vs. the predicted class label. If you change
    the normalization here, change it in retriever.py too and rebuild the KB
    (force_rebuild=True) so old un-normalized entries are replaced.
    """
    if not s:
        return ""
    return re.sub(r"[\s_\-]+", " ", str(s)).strip().lower()

_KISAN_CROP_PATTERNS = {
    "apple":       re.compile(r"\bapples?\b", re.I),
    "bell pepper": re.compile(r"\b(?:bell\s+peppers?|capsicum|shimla\s+mirch)\b", re.I),
    "cashew":      re.compile(r"\bcashews?\b", re.I),
    "cassava":     re.compile(r"\b(?:cassava|tapioca)\b", re.I),
    "cherry":      re.compile(r"\bcherr(?:y|ies)\b", re.I),
    "coffee":      re.compile(r"\bcoffee\b", re.I),
    "corn":        re.compile(r"\b(?:corn|maize)\b", re.I),
    "grape":       re.compile(r"\bgrapes?\b", re.I),
    "melon":       re.compile(r"\b(?:melons?|muskmelons?|watermelons?)\b", re.I),
    "pea":         re.compile(r"\b(?:peas?|garden\s+pea)\b", re.I),
    "peach":       re.compile(r"\bpeach(?:es)?\b", re.I),
    "potato":      re.compile(r"\bpotato(?:es)?\b", re.I),
    "pumpkin":     re.compile(r"\bpumpkins?\b", re.I),
    "rice":        re.compile(r"\b(?:rice|paddy)\b", re.I),
    "strawberry":  re.compile(r"\bstrawberr(?:y|ies)\b", re.I),
    "sugarcane":   re.compile(r"\bsugarcane\b", re.I),
    "tomato":      re.compile(r"\btomato(?:es)?\b", re.I),
    "wheat":       re.compile(r"\bwheat\b", re.I),
}

# Indian CIBRC banned / phased-out agrochemicals screened at Kisan ingest time.
_KISAN_BANNED_RE = re.compile(
    r"\b(?:benomyl|benlate|dinocap|karathane|karathen|phosphamidon|dimecron|dimacron|"
    r"tridemorph|captafol|caftaf|difolatan|foltaf|sanspor|endosulfan|"
    r"streptomycin|streptocycline|stretocycline|oxytetracycline|agrimycin|plantomycin)\b",
    re.I,
)
_BANNED_CONTEXT_GUARD_RE = re.compile(
    r"\b(?:banned|prohibited|phased\s+out|withdrawn|restricted|"
    r"do\s+not\s+(?:use|apply|spray)|never\s+(?:use|apply|spray))\b",
    re.I,
)


def _infer_kisan_crop(question: str, answer: str) -> str:
    """Infer a single model crop_norm from Kisan Q&A text when unambiguous, else 'general'."""
    combined = f"{question} {answer}"
    hits = [crop for crop, pat in _KISAN_CROP_PATTERNS.items() if pat.search(combined)]
    return hits[0] if len(hits) == 1 else "general"


def _contains_banned_kisan_chemical(text: str) -> bool:
    """Return True if any sentence in a Kisan record prescribes an Indian CIBRC-banned molecule."""
    for sent in re.split(r"(?<=[.!?])\s+|\n+", text or ""):
        if _KISAN_BANNED_RE.search(sent) and not _BANNED_CONTEXT_GUARD_RE.search(sent):
            return True
    return False


def _parse_kisan_dataset() -> List[Dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError:
        print("[KB] datasets not installed — skipping Kisan source")
        return []
    print("[KB] Loading Kisan Call Centre dataset...")
    try:
        ds = load_dataset(HF_KISAN_DATASET, split="train")
    except Exception as e:
        print(f"[KB] Could not load Kisan dataset: {e}")
        return []
    if len(ds) == 0:
        return []
    print(f"[KB] Kisan columns: {list(ds[0].keys())}")
    chunks, skipped, filtered_banned, crop_tagged = [], 0, 0, 0
    for i, row in enumerate(ds):
        question = _get_col(row, _KISAN_QUESTION_COLS)
        answer   = _get_col(row, _KISAN_ANSWER_COLS)
        if not question or not answer:
            skipped += 1
            continue
        txt = f"Farmer Query: {question}\nExpert Answer: {answer}"
        if _contains_banned_kisan_chemical(txt):
            filtered_banned += 1
            continue
        # FIXED: truncate at sentence boundary, not mid-word
        if len(txt) > 1500:
            txt = txt[:1500].rsplit(". ", 1)[0] + "."
        inferred_crop = _infer_kisan_crop(question, answer)
        if inferred_crop != "general":
            crop_tagged += 1
        chunks.append({
            "id":       f"kisan_{i}",
            "text":     txt,
            "metadata": {
                "source":         "kisan_call_centre",
                "crop":           inferred_crop.title() if inferred_crop != "general" else "general",
                "condition":      "general",
                "crop_norm":      inferred_crop,
                "condition_norm": "general",
                "chunk_type":     "qa_pair",
                "language":       "en",
            },
        })
    if skipped:
        print(f"[KB] Kisan: skipped {skipped} rows with missing question/answer")
    if filtered_banned:
        print(f"[KB] Kisan: filtered {filtered_banned} rows prescribing CIBRC-banned/phased-out chemicals")
    print(f"[KB] Kisan: {len(chunks)} Q&A pairs loaded ({crop_tagged} crop-tagged)")
    return chunks

def _build_agrobench_chunks() -> List[Dict[str, Any]]:
    local_json = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "agrobench.json",
    )
    if os.path.isfile(local_json):
        with open(local_json, "r", encoding="utf-8") as f:
            rows = json.load(f)
        chunks = []
        for i, row in enumerate(rows):
            chunks.append({
                "id":       f"agrobench_{i}",
                "text":     row["text"],
                "metadata": {
                    "source":         "agrobench",
                    "crop":           row["crop"],
                    "condition":      row["condition"],
                    "crop_norm":      _normalize_label(row["crop"]),
                    "condition_norm": _normalize_label(row["condition"]),
                    "chunk_type":     "disease_entry",
                    "language":       "en",
                },
            })
        print(f"[KB] AgroBench: {len(chunks)} entries loaded from {local_json}")
        return chunks

    try:
        from datasets import load_dataset
        token = os.environ.get("HF_TOKEN")
        ds = load_dataset(
            HF_AGROBENCH_DATASET,
            split="train",
            token=token,
        )
        chunks = []
        for i, row in enumerate(ds):
            chunks.append({
                "id":       f"agrobench_{i}",
                "text":     row["text"],
                "metadata": {
                    "source":         "agrobench",
                    "crop":           row["crop"],
                    "condition":      row["condition"],
                    "crop_norm":      _normalize_label(row["crop"]),
                    "condition_norm": _normalize_label(row["condition"]),
                    "chunk_type":     "disease_entry",
                    "language":       "en",
                },
            })
        print(f"[KB] AgroBench: {len(chunks)} entries loaded from HuggingFace")
        return chunks
    except Exception as e:
        print(f"[KB] AgroBench HF load failed: {e}")
        return []

class KnowledgeBaseBuilder:
    def __init__(self, chroma_dir: str = CHROMA_DIR, embed_model: str = EMBED_MODEL):
        os.makedirs(chroma_dir, exist_ok=True)
        self.client = chromadb.PersistentClient(path=chroma_dir)
        self.ef = SentenceTransformerEmbeddingFunction(model_name=embed_model)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.ef,
            metadata={"hnsw:space": "cosine"},
        )

    def build(self, force_rebuild: bool = False, batch_size: int = 64) -> int:
        if force_rebuild:
            print("[KB] Rebuilding from scratch...")
            self.client.delete_collection(COLLECTION_NAME)
            self.collection = self.client.get_or_create_collection(
                name=COLLECTION_NAME,
                embedding_function=self.ef,
                metadata={"hnsw:space": "cosine"},
            )
        elif self.collection.count() > 0:
            print(f"[KB] Collection already has {self.collection.count()} docs. "
                  "Pass force_rebuild=True to overwrite.")
            return self.collection.count()

        all_chunks = _build_agrobench_chunks() + _parse_kisan_dataset()
        if not all_chunks:
            print("[KB] No chunks to ingest!")
            return 0

        seen, unique = set(), []
        for c in all_chunks:
            if c["id"] not in seen:
                seen.add(c["id"])
                unique.append(c)

        total = len(unique)
        print(f"[KB] Upserting {total} chunks into ChromaDB...")
        try:
            from tqdm.auto import tqdm
            batch_iter = tqdm(range(0, total, batch_size), desc="[KB] ChromaDB upsert")
        except ImportError:
            batch_iter = range(0, total, batch_size)
        for start in batch_iter:
            batch = unique[start:start + batch_size]
            self.collection.upsert(
                ids=[c["id"] for c in batch],
                documents=[c["text"] for c in batch],
                metadatas=[c["metadata"] for c in batch],
            )
        print(f"[KB] Done. Collection size: {self.collection.count()} documents")
        return self.collection.count()

    def stats(self) -> Dict[str, Any]:
        count = self.collection.count()
        sources: Dict[str, int] = {}
        sample = self.collection.get(limit=min(count, 1000), include=["metadatas"])
        for meta in sample["metadatas"]:
            src = meta.get("source", "unknown")
            sources[src] = sources.get(src, 0) + 1
        return {"total_documents": count, "source_breakdown": sources}
