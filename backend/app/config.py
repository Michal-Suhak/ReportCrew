from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"

# Provider SDKs read their API keys (GOOGLE_API_KEY, OPENAI_API_KEY, ...) from the
# environment, so .env is loaded into os.environ. Real env vars (e.g. Codespaces
# secrets) take precedence.
load_dotenv(ENV_FILE)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    database_url: str = "postgresql://reportcrew:reportcrew@localhost:5433/reportcrew"
    # "<provider>:<model>", e.g. "openai:gpt-5-mini" (needs langchain-openai installed).
    chat_model: str = "google_genai:gemini-3.5-flash-lite"
    embedding_model: str = "google_genai:gemini-embedding-2"
    # Retries on rate limits and transient errors, handled by the provider client.
    llm_max_retries: int = 3


settings = Settings()
