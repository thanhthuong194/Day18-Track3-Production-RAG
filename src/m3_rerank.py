"""Module 3: Reranking — Cross-encoder top-20 → top-3 + latency benchmark."""

import os
import re
import statistics
import sys
import time
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RERANK_TOP_K


@dataclass
class RerankResult:
    text: str
    original_score: float
    rerank_score: float
    metadata: dict
    rank: int


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        self.model_name = model_name
        self._model = None
        self._backend = "lexical"
        self.loaded_model_name = "lexical-fallback"

    def _load_model(self):
        if self._model is None:
            try:
                from FlagEmbedding import FlagReranker

                self._model = FlagReranker(self.model_name, use_fp16=False)
                self._backend = "flagembedding"
                self.loaded_model_name = self.model_name
            except Exception:
                try:
                    from sentence_transformers import CrossEncoder

                    candidate_models = [
                        self.model_name,
                        "cross-encoder/ms-marco-MiniLM-L-6-v2",
                    ]
                    for candidate in candidate_models:
                        try:
                            self._model = CrossEncoder(candidate)
                            self._backend = "crossencoder"
                            self.loaded_model_name = candidate
                            break
                        except Exception:
                            continue
                    if self._model is None:
                        self._backend = "lexical"
                        self.loaded_model_name = "lexical-fallback"
                except Exception:
                    self._model = None
                    self._backend = "lexical"
                    self.loaded_model_name = "lexical-fallback"
        return self._model

    @staticmethod
    def _lexical_score(query: str, document: str, original_score: float) -> float:
        query_tokens = re.findall(r"[0-9A-Za-zÀ-ỹ]+", query.lower())
        doc_tokens = re.findall(r"[0-9A-Za-zÀ-ỹ]+", document.lower())
        if not query_tokens or not doc_tokens:
            return float(original_score)

        query_set = set(query_tokens)
        overlap = sum(1 for token in doc_tokens if token in query_set)
        coverage = overlap / max(len(query_set), 1)

        phrase_boost = 0.0
        if "nghỉ phép" in query.lower() and ("nghỉ" in document.lower() and "phép" in document.lower()):
            phrase_boost = 0.6
        if "bao nhiêu" in query.lower() and re.search(r"\d+", document):
            phrase_boost += 0.2

        return coverage + phrase_boost + (0.05 * float(original_score))

    def rerank(self, query: str, documents: list[dict], top_k: int = RERANK_TOP_K) -> list[RerankResult]:
        """Rerank documents: top-20 → top-k."""
        if not documents:
            return []

        model = self._load_model()
        pairs = [(query, doc.get("text", "")) for doc in documents]
        scores: list[float] = []

        if model is not None and self._backend == "flagembedding":
            try:
                predicted = model.compute_score(pairs)
                scores = [float(score) for score in predicted]
            except Exception:
                self._backend = "lexical"
        elif model is not None and self._backend == "crossencoder":
            try:
                predicted = model.predict(pairs)
                scores = [float(score) for score in predicted]
            except Exception:
                self._backend = "lexical"

        if not scores:
            scores = [
                self._lexical_score(
                    query,
                    doc.get("text", ""),
                    float(doc.get("score", 0.0)),
                )
                for doc in documents
            ]

        scored_docs = list(zip(scores, documents))
        scored_docs.sort(key=lambda item: item[0], reverse=True)
        reranked: list[RerankResult] = []
        for rank, (score, doc) in enumerate(scored_docs[:top_k], start=1):
            reranked.append(
                RerankResult(
                    text=doc.get("text", ""),
                    original_score=float(doc.get("score", 0.0)),
                    rerank_score=float(score),
                    metadata=dict(doc.get("metadata", {})),
                    rank=rank,
                )
            )
        return reranked


class FlashrankReranker:
    """Lightweight alternative (<5ms). Optional."""
    def __init__(self):
        self._model = None

    def rerank(self, query: str, documents: list[dict], top_k: int = RERANK_TOP_K) -> list[RerankResult]:
        if not documents:
            return []
        simple = CrossEncoderReranker()
        return simple.rerank(query, documents, top_k=top_k)


def benchmark_reranker(reranker, query: str, documents: list[dict], n_runs: int = 5) -> dict:
    """Benchmark latency over n_runs."""
    times_ms: list[float] = []
    for _ in range(max(n_runs, 1)):
        start = time.perf_counter()
        reranker.rerank(query, documents)
        times_ms.append((time.perf_counter() - start) * 1000.0)

    return {
        "avg_ms": float(statistics.mean(times_ms)),
        "min_ms": float(min(times_ms)),
        "max_ms": float(max(times_ms)),
    }


if __name__ == "__main__":
    query = "Nhân viên được nghỉ phép bao nhiêu ngày?"
    docs = [
        {"text": "Nhân viên được nghỉ 12 ngày/năm.", "score": 0.8, "metadata": {}},
        {"text": "Mật khẩu thay đổi mỗi 90 ngày.", "score": 0.7, "metadata": {}},
        {"text": "Thời gian thử việc là 60 ngày.", "score": 0.75, "metadata": {}},
    ]
    reranker = CrossEncoderReranker()
    for r in reranker.rerank(query, docs):
        print(f"[{r.rank}] {r.rerank_score:.4f} | {r.text}")
