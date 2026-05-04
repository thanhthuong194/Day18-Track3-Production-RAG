# Individual Reflection — Lab 18

**Tên:** Lê Thanh Thưởng

**MSSV** 2A202600106

**Module phụ trách:** M1 + M2 + M3 + M4 + M5

---

## 1. Đóng góp kỹ thuật

- Module đã implement: M1 Chunking, M2 Hybrid Search, M3 Reranking, M4 Evaluation, M5 Enrichment.
- Các hàm/class chính đã viết: `chunk_semantic`, `chunk_hierarchical`, `chunk_structure_aware`, `BM25Search`, `DenseSearch`, `reciprocal_rank_fusion`, `CrossEncoderReranker.rerank`, `evaluate_ragas`, `failure_analysis`, `enrich_chunks`.
- Số tests pass: 37/37.

## 2. Kiến thức học được

- Khái niệm mới nhất: Parent-child chunking kết hợp hybrid retrieval giúp tăng khả năng recall khi tài liệu dài.
- Điều bất ngờ nhất: Faithfulness có thể cao dù answer_relevancy thấp nếu câu trả lời chỉ copy context mà chưa “trả lời đúng câu hỏi”.
- Kết nối với bài giảng (slide nào): phần Retrieval trade-off (precision vs recall) và error tree cho failure analysis.

## 3. Khó khăn & Cách giải quyết

- Khó khăn lớn nhất: Môi trường thiếu model/service ngoài (Qdrant, reranker model, RAGAS cloud path).
- Cách giải quyết: Thiết kế fallback offline cho lần chạy đầu, sau đó bật full model (`bge-m3`, `bge-reranker-v2-m3`, OpenAI generation) khi có API key để so sánh trực tiếp hai chế độ.
- Thời gian debug: tập trung vào semantic chunking threshold, tải model lớn từ HF và kiểm tra parser báo cáo test trong `check_lab.py`.

## 4. Nếu làm lại

- Sẽ làm khác điều gì: ưu tiên tạo test set factoid bám sát nội dung PDF ngay từ đầu để benchmark sát thực hơn.
- Module nào muốn thử tiếp: tối ưu M3 với cross-encoder thật + prompt-based answer synthesis trong pipeline.

## 5. Tự đánh giá

| Tiêu chí | Tự chấm (1-5) |
|----------|---------------|
| Hiểu bài giảng | 5 |
| Code quality | 4 |
| Teamwork | 4 |
| Problem solving | 5 |
