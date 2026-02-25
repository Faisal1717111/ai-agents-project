from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # 🔐 OpenRouter API
    openrouter_api_key: str = Field(
        ...,
        alias="OPENROUTER_API_KEY",
    )

    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1",
        alias="OPENROUTER_BASE_URL",
    )

    # 🤖 Model Configuration (without provider prefix)
    model_name: str = Field(
        default="meta-llama/llama-3.1-8b-instruct",
        alias="MODEL_NAME",
    )

    max_steps: int = 10
    log_level: str = "INFO"
    log_format: str = "console"

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        populate_by_name=True,
    )

    # 👇 هذا المهم
    def resolve_model(self) -> str:
        # LiteLLM يحتاج provider prefix
        return f"openrouter/{self.model_name}"


settings = Settings()