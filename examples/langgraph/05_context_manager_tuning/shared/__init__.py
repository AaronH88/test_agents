"""
Shared utilities and context manager for LangGraph examples.

This package provides a framework-agnostic context manager with enterprise features
including multi-tenant support, document retrieval, conversation history management,
and observability.
"""

__version__ = "0.1.0"

from .context_manager import ContextManager
from .utils.config import Config

__all__ = ["ContextManager", "Config"]