from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    convex_url: str
    convex_deploy_key: str
    anthropic_api_key: str
    openai_api_key: str
    clerk_secret_key: str
    clerk_jwt_key: str = ""               
    clerk_authorized_parties: str = "http://localhost:3000"   

    

    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()