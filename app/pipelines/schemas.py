from dataclasses import dataclass, field
from enum import Enum


class ChatMode(str, Enum):
    BASELINE = "baseline"
    PROMPT = "prompt"
    RAG = "rag"
    RAG_REASONING = "rag_reasoning"
    MULTI_AGENT = "multi_agent"


RAG_MODES = frozenset({ChatMode.RAG, ChatMode.RAG_REASONING, ChatMode.MULTI_AGENT})


@dataclass
class SourceDocument:
    id: str
    source: str
    score: float
    excerpt: str


@dataclass
class ChatResult:
    answer: str
    mode: ChatMode
    model: str
    prompt_style: str | None = None
    sources: list[SourceDocument] = field(default_factory=list)
    contexts: list[str] = field(default_factory=list)
    reasoning: str | None = None
