"""Module 2: Hybrid Search — BM25 (Vietnamese) + Dense + RRF."""

import hashlib
import json
import math
import os
import re
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    BM25_TOP_K,
    COLLECTION_NAME,
    DENSE_TOP_K,
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    HYBRID_TOP_K,
    QDRANT_HOST,
    QDRANT_PORT,
)


@dataclass
class SearchResult:
    text: str
    score: float
    metadata: dict
    method: str  # "bm25", "dense", "hybrid"


def segment_vietnamese(text: str) -> str:
    """Segment Vietnamese text into words."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    try:
        from underthesea import word_tokenize

        segmented = word_tokenize(cleaned, format="text")
        if isinstance(segmented, str) and segmented.strip():
            return segmented
    except Exception:
        pass
    normalized = re.sub(r"[^\wÀ-ỹ]+", " ", cleaned.lower(), flags=re.UNICODE)
    return " ".join(normalized.split())


class BM25Search:
    def __init__(self):
        self.corpus_tokens = []
        self.documents = []
        self.bm25 = None
        self._doc_term_freqs: list[dict[str, int]] = []
        self._idf: dict[str, float] = {}
        self._avg_doc_len = 0.0

    def index(self, chunks: list[dict]) -> None:
        """Build BM25 index from chunks."""
        self.documents = list(chunks)
        self.corpus_tokens = [
            segment_vietnamese(chunk.get("text", "")).split()
            for chunk in self.documents
        ]
        self.bm25 = None

        try:
            from rank_bm25 import BM25Okapi

            self.bm25 = BM25Okapi(self.corpus_tokens)
            return
        except Exception:
            pass

        self._doc_term_freqs = []
        doc_freq: dict[str, int] = {}
        for tokens in self.corpus_tokens:
            tf: dict[str, int] = {}
            for token in tokens:
                tf[token] = tf.get(token, 0) + 1
            self._doc_term_freqs.append(tf)
            for token in tf:
                doc_freq[token] = doc_freq.get(token, 0) + 1

        doc_count = len(self.corpus_tokens)
        self._idf = {
            token: math.log(1 + ((doc_count - freq + 0.5) / (freq + 0.5)))
            for token, freq in doc_freq.items()
        }
        lengths = [len(tokens) for tokens in self.corpus_tokens]
        self._avg_doc_len = sum(lengths) / len(lengths) if lengths else 0.0

    def _fallback_scores(self, query_tokens: list[str]) -> list[float]:
        if not self.documents:
            return []

        k1 = 1.5
        b = 0.75
        scores: list[float] = []
        for tokens, tf in zip(self.corpus_tokens, self._doc_term_freqs):
            doc_len = max(len(tokens), 1)
            score = 0.0
            for term in query_tokens:
                if term not in tf:
                    continue
                term_freq = tf[term]
                idf = self._idf.get(term, 0.0)
                denom = term_freq + k1 * (
                    1 - b + b * doc_len / max(self._avg_doc_len, 1e-9)
                )
                score += idf * ((term_freq * (k1 + 1)) / denom)
            scores.append(float(score))
        return scores

    def search(self, query: str, top_k: int = BM25_TOP_K) -> list[SearchResult]:
        """Search using BM25."""
        if not self.documents:
            return []

        tokenized_query = segment_vietnamese(query).split()
        if not tokenized_query:
            tokenized_query = query.lower().split()

        if self.bm25 is not None:
            scores = [float(score) for score in self.bm25.get_scores(tokenized_query)]
        else:
            scores = self._fallback_scores(tokenized_query)

        top_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )[:top_k]
        return [
            SearchResult(
                text=self.documents[index].get("text", ""),
                score=scores[index],
                metadata=dict(self.documents[index].get("metadata", {})),
                method="bm25",
            )
            for index in top_indices
        ]


class DenseSearch:
    def __init__(self):
        self.client = None
        try:
            from qdrant_client import QdrantClient

            self.client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        except Exception:
            self.client = None
        self._encoder = None
        self.encoder_name = "hash-fallback"
        self._memory_docs: list[dict] = []
        self._memory_vectors: list[list[float]] = []

    def _get_encoder(self):
        if self._encoder is None:
            try:
                from sentence_transformers import SentenceTransformer

                candidate_models = [
                    EMBEDDING_MODEL,
                    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                    "sentence-transformers/all-MiniLM-L6-v2",
                ]
                for model_name in candidate_models:
                    try:
                        self._encoder = SentenceTransformer(model_name)
                        self.encoder_name = model_name
                        break
                    except Exception:
                        continue
                if self._encoder is None:
                    self._encoder = False
                    self.encoder_name = "hash-fallback"
            except Exception:
                self._encoder = False
                self.encoder_name = "hash-fallback"
        return self._encoder

    def _hash_vector(self, text: str) -> list[float]:
        vector = [0.0] * EMBEDDING_DIM
        tokens = segment_vietnamese(text).split() or text.lower().split()
        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).hexdigest()
            index = int(digest, 16) % EMBEDDING_DIM
            vector[index] += 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        if norm > 0:
            vector = [value / norm for value in vector]
        return vector

    def _encode_texts(self, texts: list[str]) -> list[list[float]]:
        encoder = self._get_encoder()
        if encoder:
            vectors = encoder.encode(
                texts,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            return [
                vector.tolist() if hasattr(vector, "tolist") else list(vector)
                for vector in vectors
            ]
        return [self._hash_vector(text) for text in texts]

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def index(self, chunks: list[dict], collection: str = COLLECTION_NAME) -> None:
        """Index chunks into Qdrant."""
        self._memory_docs = list(chunks)
        texts = [chunk.get("text", "") for chunk in self._memory_docs]
        self._memory_vectors = self._encode_texts(texts) if texts else []

        if self.client is None or not self._memory_docs:
            return

        try:
            from qdrant_client.models import Distance, PointStruct, VectorParams

            vector_size = len(self._memory_vectors[0]) if self._memory_vectors else EMBEDDING_DIM
            self.client.recreate_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
            points = [
                PointStruct(
                    id=index,
                    vector=vector,
                    payload={
                        **dict(chunk.get("metadata", {})),
                        "text": chunk.get("text", ""),
                    },
                )
                for index, (chunk, vector) in enumerate(
                    zip(self._memory_docs, self._memory_vectors)
                )
            ]
            self.client.upsert(collection_name=collection, points=points)
        except Exception:
            self.client = None

    def search(self, query: str, top_k: int = DENSE_TOP_K, collection: str = COLLECTION_NAME) -> list[SearchResult]:
        """Search using dense vectors."""
        if not self._memory_docs:
            return []

        query_vector = self._encode_texts([query])[0]
        if self.client is not None:
            try:
                hits = self.client.search(
                    collection_name=collection,
                    query_vector=query_vector,
                    limit=top_k,
                )
                results: list[SearchResult] = []
                for hit in hits:
                    payload = dict(hit.payload or {})
                    text = str(payload.pop("text", ""))
                    results.append(
                        SearchResult(
                            text=text,
                            score=float(hit.score),
                            metadata=payload,
                            method="dense",
                        )
                    )
                if results:
                    return results
            except Exception:
                self.client = None

        scored = []
        for doc, vector in zip(self._memory_docs, self._memory_vectors):
            score = self._cosine(query_vector, vector)
            scored.append((score, doc))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            SearchResult(
                text=doc.get("text", ""),
                score=float(score),
                metadata=dict(doc.get("metadata", {})),
                method="dense",
            )
            for score, doc in scored[:top_k]
        ]


def reciprocal_rank_fusion(results_list: list[list[SearchResult]], k: int = 60,
                           top_k: int = HYBRID_TOP_K) -> list[SearchResult]:
    """Merge ranked lists using RRF: score(d) = Σ 1/(k + rank)."""
    aggregated: dict[str, dict] = {}

    for result_list in results_list:
        for rank, result in enumerate(result_list, start=1):
            key = f"{result.text}\u241f{json.dumps(result.metadata, sort_keys=True, ensure_ascii=False, default=str)}"
            if key not in aggregated:
                aggregated[key] = {"result": result, "score": 0.0}
            aggregated[key]["score"] += 1.0 / (k + rank)

    sorted_items = sorted(
        aggregated.values(),
        key=lambda item: item["score"],
        reverse=True,
    )[:top_k]
    return [
        SearchResult(
            text=item["result"].text,
            score=float(item["score"]),
            metadata=item["result"].metadata,
            method="hybrid",
        )
        for item in sorted_items
    ]


class HybridSearch:
    """Combines BM25 + Dense + RRF. (Đã implement sẵn — dùng classes ở trên)"""
    def __init__(self):
        self.bm25 = BM25Search()
        self.dense = DenseSearch()

    def index(self, chunks: list[dict]) -> None:
        self.bm25.index(chunks)
        self.dense.index(chunks)

    def search(self, query: str, top_k: int = HYBRID_TOP_K) -> list[SearchResult]:
        bm25_results = self.bm25.search(query, top_k=BM25_TOP_K)
        dense_results = self.dense.search(query, top_k=DENSE_TOP_K)
        return reciprocal_rank_fusion([bm25_results, dense_results], top_k=top_k)


if __name__ == "__main__":
    print("Original:  Nhân viên được nghỉ phép năm")
    print(f"Segmented: {segment_vietnamese('Nhân viên được nghỉ phép năm')}")
