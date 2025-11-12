"""
Core ContextManager implementation.

Provides the main ContextManager class with enterprise features including
multi-tenant support, context scoring, and plugin architecture.
"""

import uuid
import asyncio
from datetime import datetime, timezone
from typing import Dict, List, Any, Optional, Union, Callable
from pydantic import BaseModel, Field
from dataclasses import dataclass

from .providers import ProviderManager
from .retrieval import RetrievalEngine
from .history import HistoryManager
from .observability import ObservabilityManager


class ContextPackage(BaseModel):
    """
    Container for context information provided to agents.

    This package contains all the context an agent needs including
    conversation history, retrieved documents, and metadata.
    """
    context_id: str = Field(description="Unique identifier for this context package")
    tenant_id: str = Field(description="Tenant identifier for multi-tenant isolation")
    session_id: str = Field(description="Session identifier for conversation tracking")
    run_id: str = Field(description="Unique run identifier for this execution")

    # Core context data
    messages: List[Dict[str, Any]] = Field(default_factory=list, description="Conversation messages")
    retrieved_documents: List[Dict[str, Any]] = Field(default_factory=list, description="Retrieved documents for RAG")
    system_context: Dict[str, Any] = Field(default_factory=dict, description="System-level context")

    # Quality metrics
    grounding_score: float = Field(default=0.0, description="Quality score for context grounding")
    relevance_score: float = Field(default=0.0, description="Relevance score for retrieved content")
    confidence_score: float = Field(default=0.0, description="Overall confidence in context quality")

    # Metadata
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    token_count: int = Field(default=0, description="Estimated token count for this context")
    source_count: int = Field(default=0, description="Number of source documents")

    # Provider information
    provider_info: Dict[str, Any] = Field(default_factory=dict, description="LLM provider information")

    class Config:
        arbitrary_types_allowed = True


@dataclass
class ContextConfig:
    """Configuration for the ContextManager."""

    # Basic settings
    tenant_id: str = "default"
    max_tokens: int = 4000
    max_history_messages: int = 50

    # Retrieval settings
    enable_retrieval: bool = True
    max_retrieved_docs: int = 5
    retrieval_threshold: float = 0.7

    # Provider settings
    default_provider: str = "ollama"
    fallback_providers: List[str] = None

    # Observability settings
    enable_tracing: bool = True
    enable_metrics: bool = True
    log_level: str = "INFO"

    def __post_init__(self):
        if self.fallback_providers is None:
            self.fallback_providers = ["ollama"]


class ContextManager:
    """
    Enterprise-grade context manager for AI agents.

    Provides comprehensive context management including:
    - Multi-tenant support with isolation
    - Document retrieval and RAG capabilities
    - Conversation history management
    - Provider abstraction and fallback
    - Observability and tracing
    - Plugin architecture for extensibility
    """

    def __init__(self, config: Optional[ContextConfig] = None):
        """
        Initialize the ContextManager.

        Args:
            config: Configuration for the context manager
        """
        self.config = config or ContextConfig()

        # Initialize core components
        self.provider_manager = ProviderManager.create_default_manager()
        self.retrieval_engine = RetrievalEngine()
        self.history_manager = HistoryManager(
            max_messages=self.config.max_history_messages,
            max_tokens=self.config.max_tokens
        )
        self.observability = ObservabilityManager(
            enable_tracing=self.config.enable_tracing,
            enable_metrics=self.config.enable_metrics,
            log_level=self.config.log_level
        )

        # Plugin system
        self._plugins: Dict[str, Callable] = {}

        # Session tracking
        self._sessions: Dict[str, Dict[str, Any]] = {}

    def register_plugin(self, name: str, plugin: Callable) -> None:
        """
        Register a plugin for extending context manager functionality.

        Args:
            name: Plugin name
            plugin: Plugin function
        """
        self._plugins[name] = plugin
        self.observability.log_info(f"Registered plugin: {name}")

    def build_context(
        self,
        query: str,
        tenant_id: Optional[str] = None,
        session_id: Optional[str] = None,
        run_id: Optional[str] = None,
        additional_context: Optional[Dict[str, Any]] = None
    ) -> ContextPackage:
        """
        Build a comprehensive context package for an agent.

        Args:
            query: The user query or request
            tenant_id: Tenant identifier (uses default if not provided)
            session_id: Session identifier (creates new if not provided)
            run_id: Run identifier (creates new if not provided)
            additional_context: Additional context to include

        Returns:
            ContextPackage: Complete context package for the agent
        """
        # Generate IDs
        tenant_id = tenant_id or self.config.tenant_id
        session_id = session_id or str(uuid.uuid4())
        run_id = run_id or str(uuid.uuid4())
        context_id = str(uuid.uuid4())

        # Start tracing
        with self.observability.trace_context("build_context", {
            "tenant_id": tenant_id,
            "session_id": session_id,
            "run_id": run_id,
            "context_id": context_id
        }) as trace:

            try:
                # Get conversation history
                messages = self.history_manager.get_history(
                    tenant_id=tenant_id,
                    session_id=session_id
                )

                # Add current query to messages
                current_message = {
                    "role": "user",
                    "content": query,
                    "timestamp": datetime.now(timezone.utc).isoformat()
                }
                messages.append(current_message)

                # Retrieve relevant documents if enabled
                retrieved_documents = []
                if self.config.enable_retrieval:
                    retrieved_documents = self.retrieval_engine.retrieve(
                        query=query,
                        tenant_id=tenant_id,
                        max_results=self.config.max_retrieved_docs,
                        threshold=self.config.retrieval_threshold
                    )

                # Get provider information
                provider_info = self.provider_manager.get_provider_info(
                    self.config.default_provider
                )

                # Calculate quality scores
                grounding_score = self._calculate_grounding_score(
                    query, retrieved_documents
                )
                relevance_score = self._calculate_relevance_score(
                    query, retrieved_documents, messages
                )
                confidence_score = (grounding_score + relevance_score) / 2

                # Estimate token count
                token_count = self._estimate_token_count(messages, retrieved_documents)

                # Build system context
                system_context = {
                    "tenant_id": tenant_id,
                    "session_id": session_id,
                    "query": query,
                    "retrieval_enabled": self.config.enable_retrieval,
                    **(additional_context or {})
                }

                # Apply plugins
                for plugin_name, plugin in self._plugins.items():
                    try:
                        system_context = plugin(system_context)
                    except Exception as e:
                        self.observability.log_error(
                            f"Plugin {plugin_name} failed: {str(e)}"
                        )

                # Create context package
                context_package = ContextPackage(
                    context_id=context_id,
                    tenant_id=tenant_id,
                    session_id=session_id,
                    run_id=run_id,
                    messages=messages,
                    retrieved_documents=retrieved_documents,
                    system_context=system_context,
                    grounding_score=grounding_score,
                    relevance_score=relevance_score,
                    confidence_score=confidence_score,
                    token_count=token_count,
                    source_count=len(retrieved_documents),
                    provider_info=provider_info
                )

                # Record metrics
                self.observability.record_metric("context_packages_built", 1, {
                    "tenant_id": tenant_id,
                    "has_retrieval": len(retrieved_documents) > 0
                })

                trace.set_attribute("confidence_score", confidence_score)
                trace.set_attribute("token_count", token_count)
                trace.set_attribute("source_count", len(retrieved_documents))

                return context_package

            except Exception as e:
                self.observability.log_error(f"Failed to build context: {str(e)}")
                trace.set_status("error", str(e))
                raise

    def update_history(
        self,
        context_package: ContextPackage,
        agent_response: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Update conversation history with agent response.

        Args:
            context_package: The context package used for the interaction
            agent_response: The agent's response
            metadata: Additional metadata to store with the response
        """
        response_message = {
            "role": "assistant",
            "content": agent_response,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "context_id": context_package.context_id,
            "run_id": context_package.run_id,
            "confidence_score": context_package.confidence_score,
            "source_count": context_package.source_count,
            **(metadata or {})
        }

        self.history_manager.add_message(
            tenant_id=context_package.tenant_id,
            session_id=context_package.session_id,
            message=response_message
        )

        # Record interaction metrics
        self.observability.record_metric("agent_interactions", 1, {
            "tenant_id": context_package.tenant_id,
            "confidence_score_bucket": self._get_score_bucket(context_package.confidence_score)
        })

    def get_provider(self, provider_name: Optional[str] = None):
        """
        Get an LLM provider instance.

        Args:
            provider_name: Name of the provider (uses default if not provided)

        Returns:
            LLM provider instance
        """
        provider_name = provider_name or self.config.default_provider
        return self.provider_manager.get_provider(provider_name)

    def add_documents(
        self,
        documents: List[str],
        tenant_id: Optional[str] = None,
        metadata: Optional[List[Dict[str, Any]]] = None
    ) -> None:
        """
        Add documents to the retrieval system.

        Args:
            documents: List of document texts
            tenant_id: Tenant identifier
            metadata: Optional metadata for each document
        """
        tenant_id = tenant_id or self.config.tenant_id
        return self.retrieval_engine.add_documents(
            documents=documents,
            tenant_id=tenant_id,
            metadata=metadata
        )

    def clear_session(self, tenant_id: str, session_id: str) -> None:
        """
        Clear a conversation session.

        Args:
            tenant_id: Tenant identifier
            session_id: Session identifier
        """
        self.history_manager.clear_session(tenant_id, session_id)

        # Clean up session tracking
        session_key = f"{tenant_id}:{session_id}"
        self._sessions.pop(session_key, None)

    def get_session_info(self, tenant_id: str, session_id: str) -> Dict[str, Any]:
        """
        Get information about a session.

        Args:
            tenant_id: Tenant identifier
            session_id: Session identifier

        Returns:
            Session information
        """
        return self.history_manager.get_session_info(tenant_id, session_id)

    def _calculate_grounding_score(
        self,
        query: str,
        retrieved_documents: List[Dict[str, Any]]
    ) -> float:
        """Calculate grounding score based on retrieved documents."""
        if not retrieved_documents:
            return 0.0

        # Simple scoring based on number and quality of retrieved documents
        base_score = min(len(retrieved_documents) / self.config.max_retrieved_docs, 1.0)

        # Weight by average relevance scores if available
        if retrieved_documents and "score" in retrieved_documents[0]:
            avg_relevance = sum(doc.get("score", 0.0) for doc in retrieved_documents) / len(retrieved_documents)
            return base_score * avg_relevance

        return base_score * 0.7  # Default moderate score

    def _calculate_relevance_score(
        self,
        query: str,
        retrieved_documents: List[Dict[str, Any]],
        messages: List[Dict[str, Any]]
    ) -> float:
        """Calculate relevance score based on context coherence."""
        # Simple heuristic based on query length and context
        query_words = len(query.split())
        context_messages = len(messages)
        doc_count = len(retrieved_documents)

        # Normalize factors
        query_factor = min(query_words / 10, 1.0)  # Longer queries are better
        context_factor = min(context_messages / 10, 1.0)  # More context is better
        doc_factor = min(doc_count / self.config.max_retrieved_docs, 1.0)

        return (query_factor + context_factor + doc_factor) / 3

    def _estimate_token_count(
        self,
        messages: List[Dict[str, Any]],
        retrieved_documents: List[Dict[str, Any]]
    ) -> int:
        """Estimate token count for the context."""
        # Simple estimation: ~4 characters per token
        total_chars = 0

        # Count message content
        for message in messages:
            total_chars += len(str(message.get("content", "")))

        # Count document content
        for doc in retrieved_documents:
            total_chars += len(str(doc.get("content", "")))

        return int(total_chars / 4)

    def _get_score_bucket(self, score: float) -> str:
        """Get score bucket for metrics."""
        if score >= 0.8:
            return "high"
        elif score >= 0.5:
            return "medium"
        else:
            return "low"

    async def abuild_context(self, *args, **kwargs) -> ContextPackage:
        """Async version of build_context."""
        return await asyncio.get_event_loop().run_in_executor(
            None, self.build_context, *args, **kwargs
        )

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit with cleanup."""
        # Cleanup resources if needed
        pass