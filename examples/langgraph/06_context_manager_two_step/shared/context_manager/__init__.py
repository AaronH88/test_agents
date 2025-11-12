"""
Context Manager package for AI agents.

Provides enterprise-grade context management with features like:
- Multi-tenant support
- Document retrieval and RAG
- Conversation history management
- Provider abstraction
- Observability and tracing
"""

from .core import ContextManager, ContextPackage
from .providers import ProviderManager, LLMProvider
from .retrieval import RetrievalEngine, RetrievalStrategy
from .history import ConversationHistory, HistoryManager
from .observability import ObservabilityManager, TracingConfig

__all__ = [
    "ContextManager",
    "ContextPackage",
    "ProviderManager",
    "LLMProvider",
    "RetrievalEngine",
    "RetrievalStrategy",
    "ConversationHistory",
    "HistoryManager",
    "ObservabilityManager",
    "TracingConfig"
]