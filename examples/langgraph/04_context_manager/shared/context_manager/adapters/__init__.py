"""
Framework adapters for the context manager.

Provides integration adapters for different AI frameworks:
- LangGraph: StateGraph and agent workflow integration
- LangChain: Chain and memory integration
"""

from .langgraph import LangGraphAdapter, ContextualAgentState
from .langchain import LangChainAdapter, ContextualMemory

__all__ = [
    "LangGraphAdapter",
    "ContextualAgentState",
    "LangChainAdapter",
    "ContextualMemory"
]