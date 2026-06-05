# Trạng thái dự án (dùng dữ liệu hiện có)

## Dữ liệu đang dùng

| Tài nguyên | Đường dẫn | Số lượng |
|------------|-----------|----------|
| Sản phẩm (knowledge) | `data/knowledge/products.json` | 400 SP |
| Đánh giá | `data/eval/eval_qa.jsonl` | 500 câu |
| FAISS index | `storage/faiss_index/` | Đã build |

**Tạm dừng:** thu thập Fanpage Unbee (Playwright / Graph API).

**Mới (Salework):** 3.392 SP + 75k hội thoại — `data/salework/`, index `faiss_index_salework/`, xem `docs/DANH_GIA_SALEWORK.md`.

---

## Pipeline đã triển khai

```
[1] Baseline     → LLM thuần (Ollama)
[2] Prompt       → zero-shot / few-shot / chain-of-thought
[3] RAG          → FAISS + BGE-MiniLM + products.json
[4] API + UI     → FastAPI + static/index.html
[5] Eval → Ragas 50 mẫu × 5 mode (03/06/2026) — xem `docs/CHUONG_5_THUC_NGHIEM.md`
[6] RAG + Reasoning → `rag_reasoning`
[7] Multi-Agent → `multi_agent`
```

**Đã chạy:** `run_full_experiment.ps1 -Limit 50` — kết quả `results/scores/comparison.json`

**Chưa làm:** Thực nghiệm 500 câu đầy đủ, Docker production.

---

## Chạy hệ thống

```powershell
# Terminal 1 — Ollama (nếu chưa chạy)
ollama serve

# Terminal 2 — API
cd d:\chatbot_RAG
python -m uvicorn app.api.main:app --host 0.0.0.0 --port 8000
```

- Giao diện: http://localhost:8000
- API docs: http://localhost:8000/docs

### Kiểm tra nhanh

```powershell
curl http://localhost:8000/health
```

### Đánh giá Ragas (tùy chọn)

```powershell
python scripts/run_eval_ragas.py --modes baseline prompt rag rag_reasoning multi_agent --limit 20 --score

# Hoặc cả 5 mode một lệnh:
powershell -File scripts/run_full_experiment.ps1 -Limit 50
```

Báo cáo Chương 5: `docs/CHUONG_5_THUC_NGHIEM.md`

---

## Bước tiếp theo (đề tài)

1. Chạy thực nghiệm đầy đủ (`-Limit 500` hoặc qua đêm) và điền bảng trong Chương 5
2. Docker production (tùy chọn)
