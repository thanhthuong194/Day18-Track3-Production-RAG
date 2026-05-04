# Failure Analysis — Lab 18: Production RAG

**Nhóm:** Solo (Lê Thanh Thưởng - 2A202600106)  

**Thành viên:** Lê Thanh Thưởng (2A202600106) → M1 + M2 + M3 + M4

---

## RAGAS Scores

| Metric | Naive Baseline | Production | Δ |
|--------|---------------|------------|---|
| Faithfulness | 1.0000 | 0.6276 | -0.3724 |
| Answer Relevancy | 0.5056 | 0.7099 | +0.2042 |
| Context Precision | 0.2291 | 0.1461 | -0.0830 |
| Context Recall | 0.4731 | 0.8226 | +0.3496 |

## Bottom-5 Failures

### #1
- **Question:** Bộ tài liệu gồm bao nhiêu tệp PDF chính?
- **Expected:** Có 2 tệp PDF chính trong data.
- **Got:** Câu trả lời tạo từ context nhưng không ổn định ở dạng đếm/tổng hợp.
- **Worst metric:** context_precision (0.0857)
- **Error Tree:** Output sai một phần → Context đủ nhưng lẫn nhiễu → Query OK → lỗi ở Retrieval precision + aggregation.
- **Root cause:** Retriever đưa cả đoạn liên quan khác domain, model chưa có bước aggregate theo source distinct count.
- **Suggested fix:** Metadata filter theo `source`, sau đó post-process đếm unique nguồn trước khi generation.

### #2
- **Question:** Bộ dữ liệu mẫu có tệp nào liên quan báo cáo không?
- **Expected:** Có, tệp BCTC.pdf.
- **Got:** Trả lời đúng domain nhưng chưa đủ chính xác theo tên file.
- **Worst metric:** context_precision (0.0857)
- **Error Tree:** Output gần đúng → Context nhiễu → Query OK → lỗi ở Answer grounding.
- **Root cause:** Generation chưa ép format trả lời theo entity chính xác (file name exact match).
- **Suggested fix:** Prompt yêu cầu trích đúng tên tệp từ context và ưu tiên trả về chuỗi trùng khớp.

### #3
- **Question:** Có thể dùng bộ dữ liệu này để demo RAG đa lĩnh vực không?
- **Expected:** Có, vì có cả tài liệu pháp lý và tài liệu tài chính.
- **Got:** Trả lời hợp lý nhưng context lẫn nhiều đoạn không cần thiết.
- **Worst metric:** context_precision (0.1357)
- **Error Tree:** Output đúng một phần → Context chưa gọn → Query OK → lỗi chủ yếu ở retrieval filtering.
- **Root cause:** Top-k lớn trong khi corpus nhỏ dẫn đến oversupply context.
- **Suggested fix:** Giảm top-k trước rerank và thêm đa dạng hoá theo category thay vì lấy toàn bộ candidate.

### #4
- **Question:** Nghị định 13/2023 được dùng cho dạng câu hỏi nào?
- **Expected:** Các câu hỏi về bảo vệ dữ liệu cá nhân.
- **Got:** Câu trả lời nói về nghị định nhưng lệch ý “dạng câu hỏi”.
- **Worst metric:** answer_relevancy (0.1250)
- **Error Tree:** Output lệch intent → Context đủ → Query rewrite chưa tốt theo intent-type.
- **Root cause:** Prompt chưa phân biệt câu hỏi factoid vs câu hỏi phân loại intent.
- **Suggested fix:** Thêm intent classifier (what/which/how-many/use-case) và prompt template tương ứng.

### #5
- **Question:** Bộ dữ liệu mẫu có tệp nào liên quan đến nghị định không?
- **Expected:** Có, tệp Nghi_dinh_so_13-2023_ve_bao_ve_du_lieu_ca_nhan_508ee.pdf.
- **Got:** Trả lời đúng hướng nhưng đôi lúc không nêu đủ tên tệp đầy đủ.
- **Worst metric:** context_precision (0.2214)
- **Error Tree:** Output gần đúng → Context có nhưng phân tán → Query OK.
- **Root cause:** Chunk chứa thông tin dài, câu trả lời rút gọn làm mất exact entity.
- **Suggested fix:** Bật extraction step hậu generation để normalize thành tên file chuẩn.

## Case Study (cho presentation)

**Question chọn phân tích:** Nghị định 13/2023 được dùng cho dạng câu hỏi nào?

**Error Tree walkthrough:**
1. Output đúng? → Chưa, câu trả lời không map trực diện về nhóm “use-case question”.
2. Context đúng? → Có, context nghị định đã được retrieve.
3. Query rewrite OK? → Chưa đủ; thiếu bước nhận diện intent “dùng cho dạng câu hỏi nào”.
4. Fix ở bước: thêm intent-aware prompt + answer formatting rule.

**Nếu có thêm 1 giờ, sẽ optimize:**
- Tune prompt trả lời theo intent (`định nghĩa`, `liệt kê`, `đếm`, `use-case`) thay vì một prompt chung.
- Thêm metadata filter cứng trước rerank (`category`, `source`) để tăng precision.
- Thêm bước post-processing trích xuất entity (tên file/số lượng) để tránh drift khi generation.
