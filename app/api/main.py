from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import ROOT_DIR, settings
from app.llm import llm_client
from app.pipelines.orchestrator import chat_orchestrator
from app.pipelines.schemas import ChatMode
from app.prompts import PromptStyle
from app.rag.store import get_vector_store

app = FastAPI(
    title="Chatbot RAG - E-commerce QA",
    description="Baseline, Prompt Engineering và RAG cho chatbot TMĐT",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

static_dir = ROOT_DIR / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    mode: Literal[
        "baseline", "prompt", "rag", "rag_reasoning", "multi_agent"
    ] = "rag"
    prompt_style: Literal["zero_shot", "few_shot", "chain_of_thought"] = "chain_of_thought"
    top_k: int | None = Field(default=None, ge=1, le=20)


class SourceResponse(BaseModel):
    id: str
    source: str
    score: float
    excerpt: str


class ChatResponse(BaseModel):
    answer: str
    mode: str
    model: str
    prompt_style: str | None = None
    reasoning: str | None = None
    sources: list[SourceResponse] = []


@app.get("/")
async def root():
    index_file = static_dir / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return JSONResponse(
        {"message": "Chatbot RAG API", "docs": "/docs", "health": "/health"}
    )


@app.get("/health")
async def health() -> dict:
    store = get_vector_store()
    ollama_ok = await llm_client.health_check()
    return {
        "status": "ok" if ollama_ok else "degraded",
        "ollama": ollama_ok,
        "ollama_model": settings.ollama_model,
        "rag_index_ready": store.is_ready,
        "knowledge_path": str(settings.knowledge_path),
    }


@app.get("/modes")
async def modes() -> dict:
    return {
        "modes": [
            {
                "id": ChatMode.BASELINE.value,
                "label": "Baseline",
                "description": "LLM trực tiếp, không prompt nâng cao, không RAG",
            },
            {
                "id": ChatMode.PROMPT.value,
                "label": "Prompt Engineering",
                "description": "Zero-shot, Few-shot hoặc Chain-of-Thought",
            },
            {
                "id": ChatMode.RAG.value,
                "label": "RAG",
                "description": "Truy xuất tài liệu từ kho tri thức + sinh câu trả lời",
            },
            {
                "id": ChatMode.RAG_REASONING.value,
                "label": "RAG + Reasoning",
                "description": "RAG + Self-Reflection + Self-Critique",
            },
            {
                "id": ChatMode.MULTI_AGENT.value,
                "label": "Multi-Agent",
                "description": "Planner → Retriever → Answer → Critic",
            },
        ],
        "prompt_styles": [style.value for style in PromptStyle],
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    try:
        result = await chat_orchestrator.chat(
            question=request.message.strip(),
            mode=request.mode,
            prompt_style=request.prompt_style,
            top_k=request.top_k,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Lỗi khi gọi LLM: {exc}",
        ) from exc

    return ChatResponse(
        answer=result.answer,
        mode=result.mode.value,
        model=result.model,
        prompt_style=result.prompt_style,
        reasoning=result.reasoning,
        sources=[
            SourceResponse(
                id=source.id,
                source=source.source,
                score=source.score,
                excerpt=source.excerpt,
            )
            for source in result.sources
        ],
    )


@app.post("/index/build")
async def build_index() -> dict:
    store = get_vector_store()
    if not settings.knowledge_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Không tìm thấy knowledge base: {settings.knowledge_path}",
        )
    count = store.build(settings.knowledge_path)
    return {"status": "ok", "documents_indexed": count, "index_dir": str(settings.index_dir)}
