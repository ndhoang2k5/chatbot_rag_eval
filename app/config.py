from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    ollama_timeout: float = 120.0

    chat_mode: str = "rag"
    prompt_style: str = "chain_of_thought"

    embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2"
    top_k: int = 5
    index_dir: Path = ROOT_DIR / "storage" / "faiss_index"

    knowledge_path: Path = ROOT_DIR / "data" / "knowledge" / "products.json"
    eval_path: Path = ROOT_DIR / "data" / "eval" / "eval_qa.jsonl"

    # Salework catalog (3392 SP + 75k hội thoại) — mặc định từ workspace database_for_rag
    salework_data_dir: Path = Path(r"D:\database_for_rag\data_for_rag")
    salework_knowledge_jsonl: Path = (
        ROOT_DIR / "data" / "salework" / "products_rag.jsonl"
    )
    salework_eval_path: Path = ROOT_DIR / "data" / "eval" / "eval_salework.jsonl"
    salework_training_path: Path = (
        ROOT_DIR / "data" / "salework" / "training_chat.jsonl"
    )
    salework_index_dir: Path = ROOT_DIR / "storage" / "faiss_index_salework"
    salework_ollama_model: str = "qwen2.5-salework"
    # legacy | salework — chọn knowledge + index + eval
    dataset_profile: str = "legacy"

    @property
    def active_eval_path(self) -> Path:
        if self.dataset_profile == "salework":
            return self.salework_eval_path
        return self.eval_path

    @property
    def active_knowledge_path(self) -> Path:
        if self.dataset_profile == "salework":
            return self.salework_knowledge_jsonl
        return self.knowledge_path

    @property
    def active_index_dir(self) -> Path:
        if self.dataset_profile == "salework":
            return self.salework_index_dir
        return self.index_dir

    @property
    def index_exists(self) -> bool:
        return (self.active_index_dir / "index.faiss").exists()

    @property
    def salework_index_exists(self) -> bool:
        return (self.salework_index_dir / "index.faiss").exists()


settings = Settings()
