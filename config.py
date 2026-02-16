"""
Configuration settings for AI Content Detection Platform
"""
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings"""
    
    # API Settings
    API_TITLE: str = "AI Content Detection API"
    API_VERSION: str = "1.0.0"
    DEBUG: bool = True
    
    # File Upload Limits
    MAX_FILE_SIZE_MB: float = 100.0
    MAX_TEXT_LENGTH: int = 1000000  # characters
    MAX_IMAGE_DIMENSION: int = 4096  # pixels
    MAX_VIDEO_DURATION: int = 300  # seconds (5 minutes)
    
    # Model Paths (update with actual paths in production)
    TEXT_MODEL_PATH: Optional[str] = "models/text_classifier.pt"
    IMAGE_MODEL_PATH: Optional[str] = "models/image_classifier.pt"
    
    # Processing Settings
    VIDEO_SAMPLE_FPS: float = 1.0  # Sample 1 frame per second
    MAX_VIDEO_FRAMES: int = 30
    
    # Rate Limiting
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_PER_MINUTE: int = 10
    
    # CORS Settings
    CORS_ORIGINS: list = ["http://localhost:3000", "http://localhost:5173"]
    
    # Logging
    LOG_LEVEL: str = "INFO"
    
    class Config:
        env_file = ".env"
        case_sensitive = True


# Global settings instance
settings = Settings()
