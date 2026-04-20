import os
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # base directory
    base_dir: str = Field(
        default_factory=lambda: str(Path(__file__).resolve().parents[1])
    )

    # neo4j
    neo4j_uri: str = Field(..., env="NEO4J_URI")
    neo4j_user: str = Field(..., env="NEO4J_USER")
    neo4j_password: str = Field(..., env="NEO4J_PASSWORD")
    neo4j_auth: str = Field(..., env="NEO4J_AUTH")

    @property
    def artifact_dir(self) -> Path:
        return os.path.join(self.base_dir, "artifacts")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

settings = Settings()