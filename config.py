from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    convex_url: str
    convex_deploy_key: str
    anthropic_api_key: str
    openai_api_key: str

    class Config:
        env_file = ".env"

settings = Settings()