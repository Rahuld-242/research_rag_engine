from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

class Settings(BaseSettings):
    rag_source_dir: Path
    
    model_config=SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore"    
    )
    
    @property
    def sample_papers_dir(self) -> Path:
        return PROJECT_ROOT / "raw_data" / "sample_papers"
    
settings=Settings()