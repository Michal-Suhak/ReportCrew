from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT_DIR / ".env"

# Provider SDKs read their API keys (GOOGLE_API_KEY, OPENAI_API_KEY, ...) from the
# environment, so .env is loaded into os.environ. Real env vars (e.g. Codespaces
# secrets) take precedence.
load_dotenv(ENV_FILE)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    database_url: str = "postgresql://reportcrew:reportcrew@localhost:5433/reportcrew"
    # "<provider>:<model>", e.g. "openai:gpt-5-mini" (needs langchain-openai installed).
    chat_model: str = "google_genai:gemini-3.5-flash-lite"
    # Runs locally (no API quota); e.g. "google_genai:gemini-embedding-2" for an API model.
    embedding_model: str = "huggingface:intfloat/multilingual-e5-base"
    # Vector size stored in pgvector. Changing it requires a migration and re-ingesting.
    embedding_dim: int = 768
    # Some models (E5) expect texts to be marked as query or document; empty for others.
    embedding_query_prefix: str = "query: "
    embedding_document_prefix: str = "passage: "
    # "<provider>:<model>" with a module in app/rerankers/, or None to skip reranking.
    # The local default is multilingual (Polish questions) and small enough for a CPU.
    rerank_model: str | None = "huggingface:cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    # Retries on rate limits and transient errors, handled by the provider client.
    llm_max_retries: int = 3

    data_dir: Path = ROOT_DIR / "data"


settings = Settings()
