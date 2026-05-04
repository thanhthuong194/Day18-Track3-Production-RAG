"""
Module 5: Enrichment Pipeline
==============================
Làm giàu chunks TRƯỚC khi embed: Summarize, HyQA, Contextual Prepend, Auto Metadata.

Test: pytest tests/test_m5.py
"""

import json
import os
import re
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ENABLE_REMOTE_MODELS, OPENAI_API_KEY, OPENAI_CHAT_MODEL


@dataclass
class EnrichedChunk:
    """Chunk đã được làm giàu."""
    original_text: str
    enriched_text: str
    summary: str
    hypothesis_questions: list[str]
    auto_metadata: dict
    method: str  # "contextual", "summary", "hyqa", "full"


def _get_openai_client():
    if not ENABLE_REMOTE_MODELS or not OPENAI_API_KEY:
        return None
    try:
        from openai import OpenAI

        return OpenAI(api_key=OPENAI_API_KEY)
    except Exception:
        return None


# ─── Technique 1: Chunk Summarization ────────────────────


def summarize_chunk(text: str) -> str:
    """
    Tạo summary ngắn cho chunk.
    Embed summary thay vì (hoặc cùng với) raw chunk → giảm noise.

    Args:
        text: Raw chunk text.

    Returns:
        Summary string (2-3 câu).
    """
    stripped = text.strip()
    if not stripped:
        return ""

    client = _get_openai_client()
    if client is not None:
        try:
            response = client.chat.completions.create(
                model=OPENAI_CHAT_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": "Tóm tắt đoạn văn sau trong 2-3 câu ngắn gọn bằng tiếng Việt.",
                    },
                    {"role": "user", "content": stripped},
                ],
                max_tokens=150,
            )
            content = response.choices[0].message.content
            if content:
                return content.strip()
        except Exception:
            pass

    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", stripped)
        if sentence.strip()
    ]
    if not sentences:
        return stripped[:220]
    summary = " ".join(sentences[:2]).strip()
    return summary if summary.endswith((".", "!", "?")) else f"{summary}."


# ─── Technique 2: Hypothesis Question-Answer (HyQA) ─────


def generate_hypothesis_questions(text: str, n_questions: int = 3) -> list[str]:
    """
    Generate câu hỏi mà chunk có thể trả lời.
    Index cả questions lẫn chunk → query match tốt hơn (bridge vocabulary gap).

    Args:
        text: Raw chunk text.
        n_questions: Số câu hỏi cần generate.

    Returns:
        List of question strings.
    """
    stripped = text.strip()
    if not stripped:
        return []

    client = _get_openai_client()
    if client is not None:
        try:
            response = client.chat.completions.create(
                model=OPENAI_CHAT_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            f"Dựa trên đoạn văn, tạo {n_questions} câu hỏi mà đoạn văn có thể trả lời. "
                            "Trả về mỗi câu hỏi trên 1 dòng."
                        ),
                    },
                    {"role": "user", "content": stripped},
                ],
                max_tokens=220,
            )
            content = response.choices[0].message.content or ""
            if content.strip():
                questions = []
                for line in content.splitlines():
                    line = line.strip().lstrip("0123456789.-) ").strip()
                    if line and not line.endswith("?"):
                        line = f"{line}?"
                    if line:
                        questions.append(line)
                if questions:
                    return questions[: max(n_questions, 1)]
        except Exception:
            pass

    lower = stripped.lower()
    candidates: list[str] = []
    if "nghỉ phép" in lower:
        candidates.append("Nhân viên được nghỉ phép bao nhiêu ngày mỗi năm?")
    if "mật khẩu" in lower:
        candidates.append("Mật khẩu cần thay đổi sau bao lâu?")
    if "thử việc" in lower:
        candidates.append("Thời gian thử việc được quy định như thế nào?")
    if re.search(r"\d+\s*ngày", lower):
        candidates.append("Quy định này liên quan đến bao nhiêu ngày?")
    candidates.append("Đoạn văn này đang quy định điều gì?")

    seen = set()
    questions = []
    for question in candidates:
        if question not in seen:
            seen.add(question)
            questions.append(question)
        if len(questions) >= max(n_questions, 1):
            break
    return questions


# ─── Technique 3: Contextual Prepend (Anthropic style) ──


def contextual_prepend(text: str, document_title: str = "") -> str:
    """
    Prepend context giải thích chunk nằm ở đâu trong document.
    Anthropic benchmark: giảm 49% retrieval failure (alone).

    Args:
        text: Raw chunk text.
        document_title: Tên document gốc.

    Returns:
        Text với context prepended.
    """
    stripped = text.strip()
    title = document_title.strip() or "tài liệu nội bộ"
    context_sentence = f"Ngữ cảnh: Đoạn sau được trích từ '{title}' và mô tả một quy định/chủ đề liên quan."

    client = _get_openai_client()
    if client is not None and stripped:
        try:
            response = client.chat.completions.create(
                model=OPENAI_CHAT_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Viết đúng 1 câu tiếng Việt nêu ngữ cảnh của đoạn văn trong tài liệu. "
                            "Giữ ngắn gọn, không thêm thông tin ngoài dữ liệu."
                        ),
                    },
                    {"role": "user", "content": f"Tài liệu: {title}\n\nĐoạn văn:\n{stripped}"},
                ],
                max_tokens=100,
            )
            content = response.choices[0].message.content
            if content and content.strip():
                context_sentence = content.strip()
        except Exception:
            pass

    if not stripped:
        return context_sentence
    return f"{context_sentence}\n\n{stripped}"


# ─── Technique 4: Auto Metadata Extraction ──────────────


def extract_metadata(text: str) -> dict:
    """
    LLM extract metadata tự động: topic, entities, date_range, category.

    Args:
        text: Raw chunk text.

    Returns:
        Dict with extracted metadata fields.
    """
    stripped = text.strip()
    if not stripped:
        return {}

    client = _get_openai_client()
    if client is not None:
        try:
            response = client.chat.completions.create(
                model=OPENAI_CHAT_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            'Trích xuất metadata và trả JSON: {"topic": "...", "entities": ["..."], '
                            '"category": "policy|hr|it|finance", "language": "vi|en"}'
                        ),
                    },
                    {"role": "user", "content": stripped},
                ],
                max_tokens=180,
            )
            content = response.choices[0].message.content or ""
            if content.strip():
                parsed = json.loads(content)
                if isinstance(parsed, dict):
                    return parsed
        except Exception:
            pass

    lower = stripped.lower()
    topic = "general"
    category = "policy"
    if "nghỉ phép" in lower:
        topic = "nghỉ phép"
        category = "hr"
    elif "mật khẩu" in lower or "vpn" in lower:
        topic = "bảo mật"
        category = "it"
    elif "thử việc" in lower or "nhân viên" in lower:
        topic = "nhân sự"
        category = "hr"
    elif "chi phí" in lower or "doanh thu" in lower:
        topic = "tài chính"
        category = "finance"

    entities = re.findall(r"\b[A-ZÀ-Ỹ][a-zà-ỹA-ZÀ-Ỹ0-9_-]*\b", stripped)
    entities += re.findall(r"\b\d+(?:[.,]\d+)?\b", stripped)
    deduped_entities = list(dict.fromkeys(entities))[:10]

    language = "vi" if re.search(r"[à-ỹÀ-Ỹ]", stripped) else "en"
    return {
        "topic": topic,
        "entities": deduped_entities,
        "category": category,
        "language": language,
    }


# ─── Full Enrichment Pipeline ────────────────────────────


def enrich_chunks(
    chunks: list[dict],
    methods: list[str] | None = None,
) -> list[EnrichedChunk]:
    """
    Chạy enrichment pipeline trên danh sách chunks.

    Args:
        chunks: List of {"text": str, "metadata": dict}
        methods: List of methods to apply. Default: ["contextual", "hyqa", "metadata"]
                 Options: "summary", "hyqa", "contextual", "metadata", "full"

    Returns:
        List of EnrichedChunk objects.
    """
    if methods is None:
        methods = ["contextual", "hyqa", "metadata"]

    enriched = []
    enabled = set(methods)
    use_full = "full" in enabled

    for chunk in chunks:
        text = str(chunk.get("text", "")).strip()
        base_metadata = dict(chunk.get("metadata", {}) or {})

        summary = ""
        if use_full or "summary" in enabled:
            summary = summarize_chunk(text)

        questions: list[str] = []
        if use_full or "hyqa" in enabled:
            questions = generate_hypothesis_questions(text)

        enriched_text = text
        if use_full or "contextual" in enabled:
            enriched_text = contextual_prepend(text, base_metadata.get("source", ""))

        auto_metadata = dict(base_metadata)
        if use_full or "metadata" in enabled:
            auto_metadata.update(extract_metadata(text))

        if summary and (use_full or "summary" in enabled):
            auto_metadata.setdefault("summary", summary)
        if questions:
            auto_metadata.setdefault("hypothesis_questions", questions)

        enriched.append(
            EnrichedChunk(
                original_text=text,
                enriched_text=enriched_text or text,
                summary=summary,
                hypothesis_questions=questions,
                auto_metadata=auto_metadata,
                method="+".join(methods),
            )
        )

    return enriched


# ─── Main ────────────────────────────────────────────────

if __name__ == "__main__":
    sample = "Nhân viên chính thức được nghỉ phép năm 12 ngày làm việc mỗi năm. Số ngày nghỉ phép tăng thêm 1 ngày cho mỗi 5 năm thâm niên công tác."

    print("=== Enrichment Pipeline Demo ===\n")
    print(f"Original: {sample}\n")

    s = summarize_chunk(sample)
    print(f"Summary: {s}\n")

    qs = generate_hypothesis_questions(sample)
    print(f"HyQA questions: {qs}\n")

    ctx = contextual_prepend(sample, "Sổ tay nhân viên VinUni 2024")
    print(f"Contextual: {ctx}\n")

    meta = extract_metadata(sample)
    print(f"Auto metadata: {meta}")
