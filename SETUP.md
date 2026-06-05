# Hướng dẫn chạy nhanh

## 1. Chuẩn bị dữ liệu

```powershell
cd d:\chatbot_RAG
python scripts/setup_data.py
```

Sao chép `cleaned(1).json` và `eval_qa(1).jsonl` vào `data/`.

## 2. Cài môi trường Python

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

## 3. Cài Ollama và pull model

**Cách 1 — Script tự động (Windows):**

```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_ollama.ps1
```

Sau khi cài xong, **đóng và mở lại terminal** (hoặc restart Cursor) để lệnh `ollama` nhận PATH.

Nếu vẫn báo "not recognized", dùng đường dẫn đầy đủ (model đã pull rồi thì không cần pull lại):

```powershell
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" list
```

**Cách 2 — Cài thủ công:** tải từ https://ollama.com/download, cài xong chạy:

```powershell
ollama pull qwen2.5:3b
```

(Có thể đổi model trong `.env`: `OLLAMA_MODEL=qwen3:4b`)

## 4. Build vector index (RAG)

```powershell
python scripts/build_index.py
```

## 5. Chạy API + giao diện chat

```powershell
uvicorn app.api.main:app --reload --host 0.0.0.0 --port 8000
```

Mở trình duyệt: http://localhost:8000

## 6. Chạy bằng Docker

```powershell
docker compose up -d --build
docker exec -it chatbot-ollama ollama pull qwen2.5:3b
```

API: http://localhost:8000

## Các chế độ chatbot

| Mode | Mô tả |
|------|--------|
| `baseline` | LLM trực tiếp, không RAG |
| `prompt` | Zero-shot / Few-shot / Chain-of-Thought |
| `rag` | Truy xuất FAISS + trả lời theo ngữ cảnh |

## API mẫu

```powershell
curl -X POST http://localhost:8000/chat `
  -H "Content-Type: application/json" `
  -d "{\"message\":\"Chất liệu của Mùa đông mẫu 1 là gì?\",\"mode\":\"rag\"}"
```

## Cấu trúc dự án

```
app/
  api/main.py          # FastAPI
  pipelines/           # baseline, prompt, rag
  rag/                 # embedding + FAISS
scripts/
  setup_data.py
  build_index.py
data/
  knowledge/products.json
  eval/eval_qa.jsonl
static/index.html      # Giao diện chat
```

## 7. Đánh giá bằng Ragas

Cài thêm dependencies đánh giá:

```powershell
pip install -r requirements-eval.txt
```

Chạy thử nhanh (5 câu, mode RAG):

```powershell
python scripts/run_eval_ragas.py --modes rag --limit 5 --score
```

So sánh 3 mode (baseline / prompt / rag):

```powershell
python scripts/run_eval_ragas.py --modes baseline prompt rag --limit 50 --score
```

Chỉ chấm điểm lại từ file predictions đã có:

```powershell
python scripts/run_eval_ragas.py --score-only --predictions results/predictions/rag_YYYYMMDD_HHMMSS.jsonl --mode rag
```

Kết quả lưu tại:

- `results/predictions/` — câu trả lời model sinh ra
- `results/scores/` — điểm Ragas theo từng mode
- `results/scores/comparison.json` — bảng so sánh khi chạy nhiều mode

**Metrics theo mode:**

| Mode | Ragas metrics |
|------|----------------|
| baseline, prompt | answer_relevancy, answer_correctness |
| rag | + faithfulness, context_precision, context_recall |

## 8. Dữ liệu Fanpage (tin nhắn khách hàng)

Hướng dẫn chi tiết: [docs/FACEBOOK_DATA.md](docs/FACEBOOK_DATA.md)

**Graph API (khuyến nghị):**
```powershell
pip install -r requirements-scrape.txt
python scripts/fb/collect_graph_api.py
python scripts/fb/normalize_fanpage.py
```

**Lay TAT CA inbox (khuyen nghi):**
```powershell
python scripts/fb/collect_inbox_all.py
```
(Tu dong Graph API neu co token, khong thi Playwright --full)

**Playwright thu cong:**
```powershell
playwright install chrome
python scripts/fb/collect_playwright.py --login
python scripts/fb/collect_playwright.py --headed --full
python scripts/fb/normalize_fanpage.py --source playwright
```
