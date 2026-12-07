from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    database_url: str = "postgresql+psycopg2://cine:cinepassword@localhost:5432/cinewarehouse"
    redis_url: str = "redis://localhost:6379/0"
    content_weight: float = 0.10
    collab_weight: float = 0.50
    popularity_weight: float = 0.10
    behavior_weight: float = 0.20
    temporal_weight: float = 0.10
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
