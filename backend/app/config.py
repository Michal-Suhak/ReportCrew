from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    google_api_key: str = ""
    database_url: str = "postgresql://reportcrew:reportcrew@localhost:5432/reportcrew"
    chat_model: str = "gemini-2.5-flash"
    embedding_model: str = "gemini-embedding-001"


settings = Settings()
