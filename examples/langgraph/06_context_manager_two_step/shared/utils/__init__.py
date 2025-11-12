"""
Shared utilities for the context manager.

Provides common functionality including:
- Configuration management
- Shared Pydantic models
- Utility functions
"""

from .config import Config, load_config
from .models import BaseContextModel, ContextMetadata

__all__ = [
    "Config",
    "load_config",
    "BaseContextModel",
    "ContextMetadata"
]