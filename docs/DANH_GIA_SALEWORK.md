# Đánh giá trên dữ liệu Salework mới

## Nguồn dữ liệu

| File (gốc) | Mô tả |
|------------|--------|
| `D:\database_for_rag\data_for_rag\products_rag.jsonl` | 3.392 SP — giá, tồn, tên, mã (cho RAG) |
| `training_chat.jsonl` | 75.000 hội thoại tư vấn (cho huấn luyện / eval) |

Sau import: `data/salework/`, eval: `data/eval/eval_salework.jsonl`, index: `storage/faiss_index_salework/`.

## Huấn luyện / model

1. **Modelfile (nhanh):** `scripts/create_ollama_salework_model.ps1` → `qwen2.5-salework` với system prompt giống tập training.
2. **Fine-tune LoRA đầy đủ (75k):** cần GPU riêng; dùng `training_chat.jsonl` với Unsloth/MLX — chưa tích hợp sẵn trong repo (thời gian ~nhiều giờ).

Đặt trong `.env`:

```env
DATASET_PROFILE=salework
OLLAMA_MODEL=qwen2.5-salework
```

## Chỉ số đánh giá

### Ragas (LLM judge)

- `answer_correctness`, `answer_relevancy`
- Với RAG: `faithfulness`, `context_precision`, `context_recall`

### Local (bổ sung — `app/eval/local_metrics.py`)

| Metric | Ý nghĩa |
|--------|---------|
| `token_f1` | Trùng từ với ground truth |
| `normalized_exact_match` | Khớp chuỗi sau chuẩn hóa |
| `substring_match` | Đoạn ground truth xuất hiện trong câu trả lời |
| `refusal_rate` | Tỷ lệ “không tìm thấy” / từ chối |
| `price_mention_match` | Nhắc đúng giá (nếu ground truth có giá) |
| `avg_answer_length` | Độ dài câu trả lời TB |

## So sánh Prompt vs không Prompt

Script `run_salework_evaluation.py` chạy:

| Biến thể | Mô tả |
|----------|--------|
| `baseline` | Không kỹ thuật prompt (chỉ system Salework) |
| `prompt_zero_shot` | Prompt engineering zero-shot |
| `prompt_few_shot` | Few-shot |
| `prompt_cot` | Chain-of-Thought |

Kết quả: `results/scores/salework_comparison.json` → mục `prompt_vs_baseline` (% cải thiện `token_f1`, `answer_correctness`).

## Lệnh chạy

```powershell
cd D:\chatbot_RAG
powershell -File scripts/setup_salework.ps1 -EvalLimit 500 -RunEval -RunLimit 50

# Hoặc từng bước:
python scripts/import_salework_data.py
python scripts/build_eval_salework.py --limit 500
python scripts/build_index_salework.py
python scripts/run_salework_evaluation.py --limit 50 --prompt-only --score
```

## Dừng tạm và chạy tiếp

1. **Dừng:** trong terminal đang chạy, nhấn `Ctrl+C` (một lần, đợi script lưu state).
2. **Tiếp tục** (cùng `--limit`, cùng `--all-modes` / `--prompt-only` như lần trước):

```powershell
$env:DATASET_PROFILE = "salework"
python scripts/run_salework_evaluation.py --limit 50 --all-modes --score --resume --concurrency 1
```

Script bỏ qua mode đã có file `results/predictions/salework_<variant>_*.jsonl` đủ 50 câu; nếu đã chấm Ragas thì bỏ qua luôn bước score. Tiến độ lưu tại `results/scores/salework_eval_state.json`.

**Lưu ý:** Mode đang generate dở (chưa lưu file) sẽ phải chạy lại từ đầu mode đó.

## Báo cáo LaTeX

Cập nhật số liệu từ `salework_comparison.json` vào luận văn (mục dữ liệu Salework).
