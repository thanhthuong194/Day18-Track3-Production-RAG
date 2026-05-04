# Group Report — Lab 18: Production RAG

**Nhóm:** Solo (Lê Thanh Thưởng - 2A202600106)  

**Ngày:** 2026-05-04

## Thành viên & Phân công

| Tên | Module | Hoàn thành | Tests pass |
|-----|--------|-----------|-----------|
| Lê Thanh Thưởng (2A202600106) | M1: Chunking | ✅ | 13/13 |
| Lê Thanh Thưởng (2A202600106) | M2: Hybrid Search | ✅ | 5/5 |
| Lê Thanh Thưởng (2A202600106) | M3: Reranking | ✅ | 5/5 |
| Lê Thanh Thưởng (2A202600106) | M4: Evaluation | ✅ | 4/4 |

## Kết quả RAGAS

| Metric | Naive | Production | Δ |
|--------|-------|-----------|---|
| Faithfulness | 1.0000 | 0.6276 | -0.3724 |
| Answer Relevancy | 0.5056 | 0.7099 | +0.2042 |
| Context Precision | 0.2291 | 0.1461 | -0.0830 |
| Context Recall | 0.4731 | 0.8226 | +0.3496 |

## Key Findings

1. **Biggest improvement:** Context Recall tăng mạnh +0.3496 và Answer Relevancy tăng +0.2042 khi bật semantic embedding + reranker + LLM generation.
2. **Biggest challenge:** Context Precision vẫn thấp (0.1461) do corpus nhỏ, chỉ 2 tài liệu nhưng nhiều câu hỏi cần tổng hợp theo intent; retriever vẫn trả context dư.
3. **Surprise finding:** Faithfulness giảm từ 1.0 xuống 0.6276 vì chuyển từ extractive answer sang LLM-generated answer (trả lời tự nhiên hơn nhưng dễ drift khỏi context).

## Presentation Notes (5 phút)

1. RAGAS scores (naive vs production): Faithfulness 0.6276, Answer Relevancy 0.7099, Context Precision 0.1461, Context Recall 0.8226.
2. Biggest win — module nào, tại sao: M2+M3 (hybrid search + reranker) tạo cải thiện recall lớn nhất cho truy xuất đa ý.
3. Case study — 1 failure, Error Tree walkthrough: “Nghị định 13/2023 được dùng cho dạng câu hỏi nào?” có answer_relevancy thấp do mismatch intent “dạng câu hỏi”.
4. Next optimization nếu có thêm 1 giờ: thêm query intent classifier + prompt template theo intent + metadata filter để kéo precision lên.
