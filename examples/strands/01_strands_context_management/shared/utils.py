"""
Utility functions for the Strands context management integration.
"""

import os
import logging
import hashlib
from typing import Dict, Any, Optional
from pydantic import BaseSettings, Field
from pathlib import Path


class Config(BaseSettings):
    """Configuration management for Strands integration."""

    # Strands Configuration
    strands_default_provider: str = Field(default="anthropic", env="STRANDS_DEFAULT_PROVIDER")
    strands_default_model: str = Field(default="claude-3-5-sonnet-20241022", env="STRANDS_DEFAULT_MODEL")
    strands_temperature: float = Field(default=0.7, env="STRANDS_TEMPERATURE")
    strands_max_tokens: int = Field(default=4000, env="STRANDS_MAX_TOKENS")
    strands_session_manager: str = Field(default="file", env="STRANDS_SESSION_MANAGER")
    strands_session_dir: str = Field(default="./sessions", env="STRANDS_SESSION_DIR")

    # AWS Configuration
    aws_region: str = Field(default="us-east-1", env="AWS_REGION")
    s3_session_bucket: Optional[str] = Field(default=None, env="S3_SESSION_BUCKET")
    s3_session_prefix: str = Field(default="sessions/", env="S3_SESSION_PREFIX")

    # LLM Provider Keys
    anthropic_api_key: Optional[str] = Field(default=None, env="ANTHROPIC_API_KEY")
    openai_api_key: Optional[str] = Field(default=None, env="OPENAI_API_KEY")
    openrouter_api_key: Optional[str] = Field(default=None, env="OPENROUTER_API_KEY")
    ollama_base_url: str = Field(default="http://localhost:11434", env="OLLAMA_BASE_URL")

    # Custom Context Manager Configuration
    vector_store_type: str = Field(default="chroma", env="VECTOR_STORE_TYPE")
    vector_store_path: str = Field(default="./vector_db", env="VECTOR_STORE_PATH")
    embedding_model: str = Field(default="all-MiniLM-L6-v2", env="EMBEDDING_MODEL")
    default_tuning_profile: str = Field(default="conversational", env="DEFAULT_TUNING_PROFILE")

    # Multi-tenancy
    enable_multi_tenancy: bool = Field(default=True, env="ENABLE_MULTI_TENANCY")
    default_tenant_id: str = Field(default="default", env="DEFAULT_TENANT_ID")

    # Quality Scoring
    min_grounding_score: float = Field(default=0.6, env="MIN_GROUNDING_SCORE")
    min_relevance_score: float = Field(default=0.7, env="MIN_RELEVANCE_SCORE")
    min_confidence_score: float = Field(default=0.6, env="MIN_CONFIDENCE_SCORE")

    # Observability
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    enable_structured_logging: bool = Field(default=True, env="ENABLE_STRUCTURED_LOGGING")
    enable_tracing: bool = Field(default=True, env="ENABLE_TRACING")
    enable_metrics: bool = Field(default=True, env="ENABLE_METRICS")

    # Development
    environment: str = Field(default="development", env="ENVIRONMENT")
    debug: bool = Field(default=False, env="DEBUG")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


def load_config() -> Config:
    """Load configuration from environment variables and .env file."""
    return Config()


def setup_logging(config: Config) -> None:
    """Setup logging configuration."""

    # Configure logging level
    level = getattr(logging, config.log_level.upper(), logging.INFO)

    if config.enable_structured_logging:
        # Structured logging format for production
        formatter = logging.Formatter(
            '{"timestamp": "%(asctime)s", "level": "%(levelname)s", '
            '"module": "%(name)s", "message": "%(message)s", '
            '"filename": "%(filename)s", "line": %(lineno)d}'
        )
    else:
        # Simple format for development
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Remove existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # Add console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # Reduce noise from some libraries
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def create_tenant_id(user_id: str, organization_id: Optional[str] = None) -> str:
    """Create a consistent tenant ID from user and organization information."""

    if organization_id:
        # Multi-org tenant pattern
        tenant_data = f"{organization_id}:{user_id}"
    else:
        # Single-org tenant pattern
        tenant_data = user_id

    # Create deterministic hash for consistent tenant IDs
    tenant_hash = hashlib.sha256(tenant_data.encode()).hexdigest()[:16]

    return f"tenant_{tenant_hash}"


def validate_tenant_access(tenant_id: str, user_id: str, operation: str = "read") -> bool:
    """Validate that a user has access to a tenant for a specific operation."""

    # Simple validation - in production, this would check against
    # a proper authorization system

    # Extract user info from tenant_id (if it was created with create_tenant_id)
    if tenant_id.startswith("tenant_"):
        # For now, allow access if user created the tenant
        # In production, implement proper RBAC
        return True

    # Default tenant is accessible to all
    if tenant_id == "default":
        return True

    return False


def ensure_directory_exists(path: str) -> Path:
    """Ensure a directory exists, creating it if necessary."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def format_session_id(tenant_id: str, user_id: str, session_id: Optional[str] = None) -> str:
    """Format a session ID for multi-tenant isolation."""

    if session_id is None:
        import uuid
        session_id = str(uuid.uuid4())

    return f"{tenant_id}:{user_id}:{session_id}"


def parse_session_id(formatted_session_id: str) -> Dict[str, str]:
    """Parse a formatted session ID to extract tenant, user, and session components."""

    try:
        parts = formatted_session_id.split(":")
        if len(parts) >= 3:
            return {
                "tenant_id": parts[0],
                "user_id": parts[1],
                "session_id": ":".join(parts[2:])  # Handle UUIDs with colons
            }
        else:
            # Fallback for simple session IDs
            return {
                "tenant_id": "default",
                "user_id": "anonymous",
                "session_id": formatted_session_id
            }
    except Exception:
        # Error fallback
        return {
            "tenant_id": "default",
            "user_id": "anonymous",
            "session_id": formatted_session_id
        }


def get_model_config_for_profile(profile_name: str) -> Dict[str, Any]:
    """Get model configuration parameters for a specific tuning profile."""

    # Profile-specific model configurations
    profile_configs = {
        "knowledge_heavy": {
            "temperature": 0.3,
            "max_tokens": 4000,
            "top_p": 0.95
        },
        "precision_critical": {
            "temperature": 0.1,
            "max_tokens": 3000,
            "top_p": 0.9
        },
        "conversational": {
            "temperature": 0.8,
            "max_tokens": 2000,
            "top_p": 0.95
        },
        "creative": {
            "temperature": 1.0,
            "max_tokens": 4000,
            "top_p": 0.95
        }
    }

    return profile_configs.get(profile_name, profile_configs["conversational"])