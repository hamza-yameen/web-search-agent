from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # Ignore extra fields in the environment/.env
    )

    # App Settings
    APP_NAME: str = "Web Search Agent"
    ENVIRONMENT: Literal["development", "production", "testing"] = "development"
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Server Settings
    HOST: str = "127.0.0.1"
    PORT: int = 9000

    # SerpAPI Settings
    SERPAPI_API_KEY: str = ""
    SERPAPI_TIMEOUT_SECONDS: float = 10.0

    # Gemini Settings
    GEMINI_API_KEY: str = ""


    @property
    def is_dev(self) -> bool:
        return self.ENVIRONMENT == "development"

    @property
    def is_prod(self) -> bool:
        return self.ENVIRONMENT == "production"

    @property
    def is_test(self) -> bool:
        return self.ENVIRONMENT == "testing"


# Create a single global instance of settings
settings = Settings()
