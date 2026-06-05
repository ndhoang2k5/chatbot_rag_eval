from enum import Enum


class PromptStyle(str, Enum):
    ZERO_SHOT = "zero_shot"
    FEW_SHOT = "few_shot"
    CHAIN_OF_THOUGHT = "chain_of_thought"


SYSTEM_SALEWORK = (
    "Bạn là nhân viên tư vấn bán quần áo, đồ sơ sinh và thời trang trẻ em. "
    "Xưng 'em', gọi khách 'chị/anh'. Giọng thân thiện, tự nhiên như chat shop. "
    "KHÔNG dùng cụm 'Dựa vào tài liệu', 'theo tài liệu', 'trong tài liệu'. "
    "Khi gợi ý nhiều sản phẩm, mở đầu kiểu: 'Dạ, bên em có một vài lựa chọn phù hợp:' "
    "rồi liệt kê tên, size/màu, giá bán (nếu cần). "
    "Không nêu mã sản phẩm, SKU, barcode, giá vốn, tồn kho hay tên kho nội bộ."
)

SYSTEM_BASELINE = (
    "Bạn là trợ lý tư vấn thương mại điện tử quần áo trẻ em. "
    "Trả lời ngắn gọn bằng tiếng Việt."
)

SYSTEM_PROMPT = (
    "Bạn là trợ lý tư vấn sản phẩm quần áo trẻ em. "
    "Chỉ trả lời dựa trên thông tin bạn biết. "
    "Trả lời chính xác, ngắn gọn bằng tiếng Việt."
)

SYSTEM_RAG = (
    "Bạn là trợ lý tư vấn sản phẩm quần áo trẻ em. "
    "Chỉ được trả lời dựa trên ngữ cảnh được cung cấp. "
    "Nếu ngữ cảnh không đủ thông tin, hãy nói rõ là bạn không tìm thấy thông tin. "
    "Trả lời ngắn gọn bằng tiếng Việt."
)


def resolve_system_prompt(kind: str) -> str:
    from app.config import settings

    if settings.dataset_profile != "salework":
        if kind == "baseline":
            return SYSTEM_BASELINE
        if kind == "rag":
            return SYSTEM_RAG
        return SYSTEM_PROMPT
    if kind == "rag":
        return (
            SYSTEM_SALEWORK
            + " Chỉ dùng thông tin sản phẩm trong ngữ cảnh được cung cấp. "
            "Nếu thiếu thông tin, nói nhẹ nhàng và hỏi thêm (cân nặng/chiều cao bé, size...)."
        )
    return SYSTEM_SALEWORK

FEW_SHOT_EXAMPLES = """
Ví dụ 1:
Câu hỏi: Mùa đông mẫu 1 thuộc danh mục nào?
Trả lời: Mùa đông mẫu 1 thuộc danh mục Mùa đông.

Ví dụ 2:
Câu hỏi: Chất liệu của Bé gái mẫu 4 là gì?
Trả lời: Bé gái mẫu 4 được làm từ Vải muslin.

Ví dụ 3:
Câu hỏi: Cách bảo quản Mùa hè mẫu 3 như thế nào?
Trả lời: Giặt ở nhiệt độ dưới 40 độ C, không dùng thuốc tẩy.
""".strip()


def build_prompt_message(question: str, style: PromptStyle) -> str:
    if style == PromptStyle.ZERO_SHOT:
        return f"Câu hỏi: {question}\nTrả lời:"

    if style == PromptStyle.FEW_SHOT:
        return f"{FEW_SHOT_EXAMPLES}\n\nCâu hỏi: {question}\nTrả lời:"

    if style == PromptStyle.CHAIN_OF_THOUGHT:
        return (
            f"Câu hỏi: {question}\n"
            "Hãy suy nghĩ từng bước trước khi đưa ra câu trả lời cuối cùng.\n"
            "Định dạng:\n"
            "Suy luận: ...\n"
            "Trả lời:"
        )

    raise ValueError(f"Unsupported prompt style: {style}")


SYSTEM_REASONING = (
    "Bạn là trợ lý đánh giá câu trả lời tư vấn sản phẩm. "
    "Chỉ dựa trên ngữ cảnh tài liệu. Trả lời bằng tiếng Việt."
)

SYSTEM_PLANNER = (
    "Bạn là Planner Agent: phân tích câu hỏi khách hàng về quần áo trẻ em "
    "và lập kế hoạch truy xuất thông tin. Trả lời ngắn gọn bằng tiếng Việt."
)

SYSTEM_CRITIC = (
    "Bạn là Critic Agent: kiểm tra câu trả lời có khớp ngữ cảnh, đủ thông tin, "
    "không bịa đặt. Trả lời bằng tiếng Việt."
)


def format_context_block(contexts: list[str]) -> str:
    from app.config import settings

    label = "Sản phẩm" if settings.dataset_profile == "salework" else "Tài liệu"
    return "\n\n---\n\n".join(
        f"[{label} {index + 1}]\n{chunk}" for index, chunk in enumerate(contexts)
    )


def build_rag_draft_prompt(question: str, contexts: list[str]) -> str:
    from app.config import settings

    header = (
        "Thông tin sản phẩm:\n"
        if settings.dataset_profile == "salework"
        else "Ngữ cảnh tài liệu:\n"
    )
    return (
        f"{header}"
        f"{format_context_block(contexts)}\n\n"
        f"Câu hỏi: {question}\n"
        "Viết bản nháp câu trả lời cho khách (xưng em, không nói 'dựa vào tài liệu'):\n"
        "Bản nháp:"
    )


def build_reflection_prompt(question: str, contexts: list[str], draft: str) -> str:
    return (
        "Ngữ cảnh tài liệu:\n"
        f"{format_context_block(contexts)}\n\n"
        f"Câu hỏi: {question}\n\n"
        f"Bản nháp câu trả lời:\n{draft}\n\n"
        "Hãy tự rà soát (Self-Reflection): bản nháp có đúng ngữ cảnh không? "
        "Thiếu sót gì? Liệt kê ngắn gọn.\n"
        "Đánh giá:"
    )


def build_critique_prompt(
    question: str, contexts: list[str], draft: str, reflection: str
) -> str:
    return (
        "Ngữ cảnh tài liệu:\n"
        f"{format_context_block(contexts)}\n\n"
        f"Câu hỏi: {question}\n\n"
        f"Bản nháp:\n{draft}\n\n"
        f"Đánh giá reflection:\n{reflection}\n\n"
        "Hãy tự phê bình (Self-Critique) và viết câu trả lời cuối cùng ngắn gọn, chính xác.\n"
        "Định dạng:\n"
        "Phê bình: ...\n"
        "Trả lời cuối:"
    )


def build_planner_prompt(question: str) -> str:
    return (
        f"Câu hỏi khách hàng: {question}\n\n"
        "Lập kế hoạch xử lý:\n"
        "1) Ý định câu hỏi (1 câu)\n"
        "2) Từ khóa truy xuất (3-5 từ/cụm, cách nhau bởi dấu phẩy)\n"
        "3) Thông tin cần tìm trong kho sản phẩm\n"
        "Kế hoạch:"
    )


def build_answer_agent_prompt(question: str, contexts: list[str], plan: str) -> str:
    from app.config import settings

    header = (
        "Thông tin sản phẩm:\n"
        if settings.dataset_profile == "salework"
        else "Ngữ cảnh tài liệu:\n"
    )
    style_hint = (
        "Trả lời như nhân viên shop (xưng em). "
        "Nếu gợi ý nhiều mẫu: 'Dạ, bên em có một vài lựa chọn phù hợp:'.\n"
        if settings.dataset_profile == "salework"
        else "Sinh câu trả lời dựa trên ngữ cảnh (Answer Agent):\n"
    )
    return (
        f"Kế hoạch Planner:\n{plan}\n\n"
        f"{header}"
        f"{format_context_block(contexts)}\n\n"
        f"Câu hỏi: {question}\n"
        f"{style_hint}"
        "Trả lời:"
    )


def build_critic_prompt(question: str, contexts: list[str], answer: str) -> str:
    return (
        "Ngữ cảnh tài liệu:\n"
        f"{format_context_block(contexts)}\n\n"
        f"Câu hỏi: {question}\n\n"
        f"Câu trả lời cần kiểm tra:\n{answer}\n\n"
        "Critic Agent — đánh giá PASS hoặc FAIL, nêu lỗi nếu có.\n"
        "Nếu FAIL, viết câu trả lời đã sửa ngắn gọn.\n"
        "Định dạng:\n"
        "Kết luận: PASS hoặc FAIL\n"
        "Ghi chú: ...\n"
        "Trả lời cuối:"
    )


def polish_salework_reply(text: str) -> str:
    """Chuẩn hóa giọng tư vấn Salework và bỏ dòng nội bộ nếu model lặp lại."""
    import re

    from app.rag.documents import sanitize_customer_context

    cleaned = sanitize_customer_context(text)
    cleaned = re.sub(
        r"(?i)dựa vào tài liệu,?\s*có một số lựa chọn phù hợp\s*:?",
        "Dạ, bên em có một vài lựa chọn phù hợp:",
        cleaned,
    )
    cleaned = re.sub(r"(?i)dựa vào tài liệu,?\s*", "", cleaned)
    cleaned = re.sub(r"(?i)theo tài liệu,?\s*", "", cleaned)
    return cleaned.strip()


def maybe_polish_customer_reply(text: str) -> str:
    from app.config import settings

    if settings.dataset_profile == "salework":
        return polish_salework_reply(text)
    return text


def extract_final_answer(critic_text: str, fallback: str) -> str:
    marker = "Trả lời cuối:"
    if marker in critic_text:
        final = critic_text.split(marker, 1)[-1].strip()
        if final:
            return final
    marker2 = "Trả lời:"
    if marker2 in critic_text:
        parts = critic_text.split(marker2)
        final = parts[-1].strip()
        if final:
            return final
    return fallback


def extract_reasoning_final(critique_text: str, draft: str) -> str:
    marker = "Trả lời cuối:"
    if marker in critique_text:
        final = critique_text.split(marker, 1)[-1].strip()
        if final:
            return final
    if "Trả lời:" in critique_text:
        return critique_text.split("Trả lời:")[-1].strip() or draft
    return critique_text.strip() or draft


def build_rag_prompt(question: str, contexts: list[str], *, use_cot: bool = False) -> str:
    from app.config import settings

    label = "Sản phẩm" if settings.dataset_profile == "salework" else "Tài liệu"
    context_block = "\n\n---\n\n".join(
        f"[{label} {index + 1}]\n{chunk}" for index, chunk in enumerate(contexts)
    )
    reasoning_hint = (
        "Suy nghĩ ngắn gọn trước khi trả lời khách.\n"
        if use_cot
        else ""
    )
    if settings.dataset_profile == "salework":
        return (
            "Thông tin sản phẩm tham khảo:\n"
            f"{context_block}\n\n"
            f"Câu hỏi khách: {question}\n"
            f"{reasoning_hint}"
            "Trả lời như nhân viên shop (xưng em). "
            "Nếu gợi ý nhiều mẫu, bắt đầu bằng 'Dạ, bên em có một vài lựa chọn phù hợp:'.\n"
            "Trả lời:"
        )
    return (
        "Ngữ cảnh tài liệu:\n"
        f"{context_block}\n\n"
        f"Câu hỏi: {question}\n"
        f"{reasoning_hint}"
        "Chỉ trả lời dựa trên ngữ cảnh. Trả lời:"
    )
