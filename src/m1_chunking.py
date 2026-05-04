"""
Module 1: Advanced Chunking Strategies
=======================================
Implement semantic, hierarchical, và structure-aware chunking.
So sánh với basic chunking (baseline) để thấy improvement.

Test: pytest tests/test_m1.py
"""

import glob
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Iterable

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DATA_DIR,
    HIERARCHICAL_CHILD_SIZE,
    HIERARCHICAL_PARENT_SIZE,
    SEMANTIC_THRESHOLD,
)


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)
    parent_id: str | None = None


def load_documents(data_dir: str = DATA_DIR) -> list[dict]:
    """Load markdown/text/pdf files from data/."""
    docs = []
    patterns = ("*.md", "*.txt", "*.pdf")
    for pattern in patterns:
        for fp in sorted(glob.glob(os.path.join(data_dir, pattern))):
            source = os.path.basename(fp)
            text = ""
            if fp.endswith((".md", ".txt")):
                with open(fp, encoding="utf-8") as f:
                    text = f.read()
            elif fp.endswith(".pdf"):
                try:
                    from pypdf import PdfReader

                    reader = PdfReader(fp)
                    text = "\n".join((page.extract_text() or "") for page in reader.pages)
                except Exception:
                    text = ""

            if not text.strip():
                text = f"Tài liệu nguồn: {source}"
            docs.append({"text": text, "metadata": {"source": source}})
    return docs


# ─── Baseline: Basic Chunking (để so sánh) ──────────────


def chunk_basic(text: str, chunk_size: int = 500, metadata: dict | None = None) -> list[Chunk]:
    """
    Basic chunking: split theo paragraph (\\n\\n).
    Đây là baseline — KHÔNG phải mục tiêu của module này.
    (Đã implement sẵn)
    """
    metadata = metadata or {}
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current = ""
    for i, para in enumerate(paragraphs):
        if len(current) + len(para) > chunk_size and current:
            chunks.append(Chunk(text=current.strip(), metadata={**metadata, "chunk_index": len(chunks)}))
            current = ""
        current += para + "\n\n"
    if current.strip():
        chunks.append(Chunk(text=current.strip(), metadata={**metadata, "chunk_index": len(chunks)}))
    return chunks


# ─── Strategy 1: Semantic Chunking ───────────────────────


def chunk_semantic(text: str, threshold: float = SEMANTIC_THRESHOLD,
                   metadata: dict | None = None) -> list[Chunk]:
    """
    Split text by sentence similarity — nhóm câu cùng chủ đề.
    Tốt hơn basic vì không cắt giữa ý.

    Args:
        text: Input text.
        threshold: Cosine similarity threshold. Dưới threshold → tách chunk mới.
        metadata: Metadata gắn vào mỗi chunk.

    Returns:
        List of Chunk objects grouped by semantic similarity.
    """
    metadata = metadata or {}
    stripped = text.strip()
    if not stripped:
        return []

    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+|\n{2,}", stripped)
        if s.strip()
    ]
    if not sentences:
        return [Chunk(text=stripped, metadata={**metadata, "chunk_index": 0, "strategy": "semantic"})]
    if len(sentences) == 1:
        return [Chunk(text=sentences[0], metadata={**metadata, "chunk_index": 0, "strategy": "semantic"})]

    def _tokenize(sentence: str) -> set[str]:
        return {
            token
            for token in re.findall(r"[0-9A-Za-zÀ-ỹ]+", sentence.lower())
            if token
        }

    def _jaccard(a: set[str], b: set[str]) -> float:
        if not a and not b:
            return 1.0
        union = a | b
        if not union:
            return 0.0
        return len(a & b) / len(union)

    similarities: list[float] = []
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        embeddings = model.encode(sentences, normalize_embeddings=True)
        for i in range(1, len(sentences)):
            prev = embeddings[i - 1]
            curr = embeddings[i]
            dot = sum(float(a) * float(b) for a, b in zip(prev, curr))
            similarities.append(dot)
    except Exception:
        tokenized = [_tokenize(s) for s in sentences]
        for i in range(1, len(sentences)):
            similarities.append(_jaccard(tokenized[i - 1], tokenized[i]))

    groups: list[list[str]] = []
    current_group = [sentences[0]]
    min_group_chars = 120
    for idx, sentence in enumerate(sentences[1:], start=1):
        similarity = similarities[idx - 1]
        current_size = len(" ".join(current_group))
        if similarity < threshold and current_size >= min_group_chars:
            groups.append(current_group)
            current_group = [sentence]
        else:
            current_group.append(sentence)
    groups.append(current_group)

    chunks: list[Chunk] = []
    for i, group in enumerate(groups):
        chunk_text = " ".join(group).strip()
        if chunk_text:
            chunks.append(
                Chunk(
                    text=chunk_text,
                    metadata={**metadata, "chunk_index": i, "strategy": "semantic"},
                )
            )
    return chunks


# ─── Strategy 2: Hierarchical Chunking ──────────────────


def chunk_hierarchical(text: str, parent_size: int = HIERARCHICAL_PARENT_SIZE,
                       child_size: int = HIERARCHICAL_CHILD_SIZE,
                       metadata: dict | None = None) -> tuple[list[Chunk], list[Chunk]]:
    """
    Parent-child hierarchy: retrieve child (precision) → return parent (context).
    Đây là default recommendation cho production RAG.

    Args:
        text: Input text.
        parent_size: Chars per parent chunk.
        child_size: Chars per child chunk.
        metadata: Metadata gắn vào mỗi chunk.

    Returns:
        (parents, children) — mỗi child có parent_id link đến parent.
    """
    metadata = metadata or {}
    stripped = text.strip()
    if not stripped:
        return [], []

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", stripped) if p.strip()]
    if not paragraphs:
        paragraphs = [stripped]

    parents: list[Chunk] = []
    children: list[Chunk] = []
    current_parts: list[str] = []
    current_len = 0

    def _flush_parent(parts: Iterable[str]) -> None:
        parent_text = "\n\n".join(parts).strip()
        if not parent_text:
            return
        parent_id = f"parent_{len(parents)}"
        parent_chunk = Chunk(
            text=parent_text,
            metadata={
                **metadata,
                "strategy": "hierarchical",
                "chunk_type": "parent",
                "parent_id": parent_id,
                "chunk_index": len(parents),
            },
        )
        parents.append(parent_chunk)

        child_index = 0
        for start in range(0, len(parent_text), max(child_size, 1)):
            child_text = parent_text[start:start + max(child_size, 1)].strip()
            if not child_text:
                continue
            children.append(
                Chunk(
                    text=child_text,
                    metadata={
                        **metadata,
                        "strategy": "hierarchical",
                        "chunk_type": "child",
                        "chunk_index": child_index,
                    },
                    parent_id=parent_id,
                )
            )
            child_index += 1

    for para in paragraphs:
        para_len = len(para)
        if current_parts and current_len + para_len > max(parent_size, 1):
            _flush_parent(current_parts)
            current_parts = []
            current_len = 0
        current_parts.append(para)
        current_len += para_len

    if current_parts:
        _flush_parent(current_parts)

    return parents, children


# ─── Strategy 3: Structure-Aware Chunking ────────────────


def chunk_structure_aware(text: str, metadata: dict | None = None) -> list[Chunk]:
    """
    Parse markdown headers → chunk theo logical structure.
    Giữ nguyên tables, code blocks, lists — không cắt giữa chừng.

    Args:
        text: Markdown text.
        metadata: Metadata gắn vào mỗi chunk.

    Returns:
        List of Chunk objects, mỗi chunk = 1 section (header + content).
    """
    metadata = metadata or {}
    stripped = text.strip()
    if not stripped:
        return []

    chunks: list[Chunk] = []
    current_header = "# Introduction"
    current_content: list[str] = []

    def _flush() -> None:
        content = "\n".join(current_content).strip()
        if not content:
            return
        section_name = current_header.lstrip("#").strip() or "Introduction"
        chunks.append(
            Chunk(
                text=f"{current_header}\n\n{content}".strip(),
                metadata={
                    **metadata,
                    "strategy": "structure",
                    "section": section_name,
                    "chunk_index": len(chunks),
                },
            )
        )

    for line in stripped.splitlines():
        if re.match(r"^#{1,3}\s+\S", line):
            _flush()
            current_header = line.strip()
            current_content = []
            continue
        current_content.append(line)
    _flush()

    if not chunks:
        chunks.append(
            Chunk(
                text=stripped,
                metadata={**metadata, "strategy": "structure", "section": "Introduction", "chunk_index": 0},
            )
        )
    return chunks


# ─── A/B Test: Compare All Strategies ────────────────────


def compare_strategies(documents: list[dict]) -> dict:
    """
    Run all strategies on documents and compare.

    Returns:
        {"basic": {...}, "semantic": {...}, "hierarchical": {...}, "structure": {...}}
    """
    def _length_stats(chunks: list[Chunk]) -> dict:
        lengths = [len(chunk.text) for chunk in chunks if chunk.text.strip()]
        if not lengths:
            return {"num_chunks": 0, "avg_length": 0.0, "min_length": 0, "max_length": 0}
        return {
            "num_chunks": len(lengths),
            "avg_length": sum(lengths) / len(lengths),
            "min_length": min(lengths),
            "max_length": max(lengths),
        }

    basic_chunks: list[Chunk] = []
    semantic_chunks: list[Chunk] = []
    structure_chunks: list[Chunk] = []
    all_parents: list[Chunk] = []
    all_children: list[Chunk] = []

    for doc in documents:
        text = doc.get("text", "")
        metadata = doc.get("metadata", {})
        basic_chunks.extend(chunk_basic(text, metadata=metadata))
        semantic_chunks.extend(chunk_semantic(text, metadata=metadata))
        parents, children = chunk_hierarchical(text, metadata=metadata)
        all_parents.extend(parents)
        all_children.extend(children)
        structure_chunks.extend(chunk_structure_aware(text, metadata=metadata))

    parent_stats = _length_stats(all_parents)
    child_stats = _length_stats(all_children)
    return {
        "basic": _length_stats(basic_chunks),
        "semantic": _length_stats(semantic_chunks),
        "hierarchical": {
            "num_chunks": child_stats["num_chunks"],
            "parent_chunks": parent_stats["num_chunks"],
            "child_chunks": child_stats["num_chunks"],
            "avg_parent_length": parent_stats["avg_length"],
            "avg_child_length": child_stats["avg_length"],
            "min_length": child_stats["min_length"],
            "max_length": child_stats["max_length"],
        },
        "structure": _length_stats(structure_chunks),
    }


if __name__ == "__main__":
    docs = load_documents()
    print(f"Loaded {len(docs)} documents")
    results = compare_strategies(docs)
    for name, stats in results.items():
        print(f"  {name}: {stats}")
