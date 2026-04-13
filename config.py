from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    # Gemini Authentication (REQUIRED - get from gemini.google.com cookies)
    gemini_psid: str
    gemini_psidts: Optional[str] = None
    
    # Server Settings
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"
    
    # Cookie Persistence (for Docker/containers)
    cookie_path: Optional[str] = None
    
    # Rate Limiting (basic)
    requests_per_minute: int = 60
    
    # Default Model (use "unspecified" for auto)
    default_model: str = "unspecified"
    
    class Config:
        env_file = ".env"
        case_sensitive = False

settings = Settings()