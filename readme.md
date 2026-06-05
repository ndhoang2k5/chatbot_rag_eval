# Chatbot RAG — Tư vấn thương mại điện tử

Hệ thống chatbot so sánh 5 pipeline: **Baseline**, **Prompt Engineering**, **RAG**, **RAG + Reasoning**, **Multi-Agent**.  
Backend FastAPI + Ollama (`qwen2.5:3b`), dữ liệu mặc định catalog **Salework** (~3.392 sản phẩm).

---

## Yêu cầu

| Thành phần | Phiên bản gợi ý |
|------------|-----------------|
| Python | 3.12+ |
| Git | Bất kỳ |
| Ollama | [ollama.com/download](https://ollama.com/download) |
| RAM | ≥ 8 GB (chạy LLM + embedding trên CPU) |

---

## 1. Kéo mã nguồn về

```powershell
git clone https://github.com/ndhoang2k5/chatbot_rag_eval.git chatbot_RAG
cd chatbot_RAG
```

Nếu đã clone trước đó, cập nhật bản mới:

```powershell
cd chatbot_RAG
git pull
```

---

## 2. Cài môi trường Python

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Chỉnh file `.env` nếu cần (mặc định dùng `qwen2.5:3b`):

```env
OLLAMA_MODEL=qwen2.5:3b
DATASET_PROFILE=salework
```

> `DATASET_PROFILE=salework` bật catalog Salework + index FAISS riêng. Bỏ hoặc đặt `legacy` để dùng bộ dữ liệu cũ 400 SP.

---

## 3. Cài Ollama và tải model

**Cách nhanh (Windows):**

```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_ollama.ps1
```

Đóng và mở lại terminal, rồi:

```powershell
ollama pull qwen2.5:3b
ollama list
```

Nếu lệnh `ollama` không nhận, dùng đường dẫn đầy đủ:

```powershell
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" pull qwen2.5:3b
```

Đảm bảo Ollama đang chạy (icon tray hoặc app Ollama mở nền).

---

## 4. Chuẩn bị dữ liệu Salework

Dự án import catalog từ thư mục ngoài (mặc định `D:\database_for_rag\data_for_rag`).  
Cần có các file: `products_rag.jsonl`, `training_chat.jsonl`, ...

**Nếu dữ liệu ở chỗ khác**, sửa trong `.env`:

```env
SALEWORK_DATA_DIR=D:\duong\dan\data_for_rag
```

**Chạy setup một lần** (import + tạo eval + build FAISS):

```powershell
$env:DATASET_PROFILE = "salework"
powershell -File scripts/setup_salework.ps1
```

Hoặc từng bước thủ công:

```powershell
$env:DATASET_PROFILE = "salework"
python scripts/import_salework_data.py
python scripts/build_eval_salework.py --limit 500
python scripts/build_index_salework.py
```

Sau bước này cần có:

- `data/salework/products_rag.jsonl`
- `data/eval/eval_salework.jsonl`
- `storage/faiss_index_salework/index.faiss`

---

## 5. Chạy chatbot

```powershell
$env:DATASET_PROFILE = "salework"
uvicorn app.api.main:app --reload --host 0.0.0.0 --port 8000
```

Mở trình duyệt: **http://localhost:8000**

Kiểm tra health:

```powershell
curl http://localhost:8000/health
```

### Các chế độ chat

| `mode` | Mô tả |
|--------|--------|
| `baseline` | LLM trực tiếp, không RAG |
| `prompt` | Zero-shot / Few-shot / Chain-of-Thought (`prompt_style`) |
| `rag` | Truy xuất FAISS + trả lời theo catalog |
| `rag_reasoning` | RAG + Reflection + Critique |
| `multi_agent` | Planner → Retriever → Answer → Critic |

**Ví dụ gọi API:**

```powershell
curl -X POST http://localhost:8000/chat `
  -H "Content-Type: application/json" `
  -d "{\"message\":\"Tu van size Thú Vui Nhộn size 1 giup em\",\"mode\":\"rag\"}"
```

### Lỗi thường gặp

| Lỗi | Cách xử lý |
|-----|------------|
| Port 8000 bị chiếm | Đổi port: `--port 8001` hoặc tắt process `python`/`uvicorn` cũ |
| `RAG index chưa được xây dựng` | Chạy lại `python scripts/build_index_salework.py` |
| Ollama không kết nối | Kiểm tra `http://localhost:11434/api/tags` |
| Thiếu dữ liệu Salework | Kiểm tra `SALEWORK_DATA_DIR` và chạy `import_salework_data.py` |

---

## 6. Chạy đánh giá (tùy chọn)

Cài thêm gói eval:

```powershell
pip install -r requirements-eval.txt
```

Chạy thử 50 câu, tất cả mode:

```powershell
$env:DATASET_PROFILE = "salework"
python scripts/run_salework_evaluation.py --limit 50 --all-modes --score --resume
```

Kết quả: `results/scores/salework_comparison.json`

Chi tiết: [docs/DANH_GIA_SALEWORK.md](docs/DANH_GIA_SALEWORK.md)

---

## 7. Docker (tùy chọn)

```powershell
docker compose up -d --build
docker exec -it chatbot-ollama ollama pull qwen2.5:3b
```

API: http://localhost:8000

> Docker mặc định dùng profile `legacy`. Muốn Salework cần mount `data/salework` và set biến môi trường tương ứng.

---

## Cấu trúc thư mục chính

```
app/
  api/main.py           # FastAPI + giao diện web
  pipelines/            # baseline, prompt, rag, reasoning, multi_agent
  rag/                  # embedding + FAISS
  eval/                 # Ragas + metric cục bộ
scripts/
  setup_salework.ps1    # Setup dữ liệu Salework một lần
  run_salework_evaluation.py
data/
  salework/             # Catalog sau import
  eval/                 # Tập câu hỏi kiểm thử
storage/
  faiss_index_salework/ # Vector index
static/index.html       # UI chat
docs/latex/report.tex   # Báo cáo dự án
```

---

## Tài liệu thêm

- [SETUP.md](SETUP.md) — Hướng dẫn chi tiết + bộ dữ liệu legacy
- [docs/DANH_GIA_SALEWORK.md](docs/DANH_GIA_SALEWORK.md) — Đánh giá và metric
- [PIPELINE_STATUS.md](PIPELINE_STATUS.md) — Trạng thái từng pipeline
