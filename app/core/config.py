from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    OLLAMA_HOST: str
    LLM_MODEL_REFINER: str
    EMBEDDNIG_MODEL: str
    QDRANT_HOST: str
    QDRANT_PORT: int
    COLLECTION_NAME: str
    RERANKER_MODEL: str
    LLM_MODEL: str
    MINIO_USER: str
    MINIO_PASSWORD: str
    MINIO_HOST: str
    MINIO_PORT: int
    RABBITMQ_USER: str
    RABBITMQ_PASS: str
    RABBITMQ_HOST: str
    RABBITMQ_QUEUE: str
    OPENAI_MODEL: str
    OPENAI_API: str

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


settings = Settings()
