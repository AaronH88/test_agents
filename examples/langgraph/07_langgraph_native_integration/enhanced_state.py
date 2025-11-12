"""
Enhanced state management for LangGraph-native context integration.

This module provides state classes and reducers that integrate custom context
management features directly into LangGraph's native state management system.
"""

from typing import TypedDict, Annotated, List, Dict, Any, Optional
from datetime import datetime, timezone
from dataclasses import dataclass
from operator import add
import uuid

try:
    from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
    from langgraph.graph.message import add_messages
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    BaseMessage = Any
    add_messages = list


def merge_quality_scores(current: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    """
    Custom reducer for quality scores that preserves the highest values.

    This reducer maintains quality metrics across state updates while ensuring
    that the best scores are retained and timestamped appropriately.
    """
    if not current:
        return {
            **update,
            "last_updated": datetime.now(timezone.utc).isoformat()
        }

    return {
        "grounding_score": max(
            current.get("grounding_score", 0.0),
            update.get("grounding_score", 0.0)
        ),
        "relevance_score": max(
            current.get("relevance_score", 0.0),
            update.get("relevance_score", 0.0)
        ),
        "confidence_score": max(
            current.get("confidence_score", 0.0),
            update.get("confidence_score", 0.0)
        ),
        "calculation_count": current.get("calculation_count", 0) + 1,
        "last_updated": datetime.now(timezone.utc).isoformat(),
        "source": update.get("source", "unknown")
    }


def merge_context_metadata(current: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    """
    Custom reducer for context metadata that preserves important information.

    Merges context metadata while maintaining tenant isolation and tracking
    context evolution across the conversation.
    """
    if not current:
        return {
            **update,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "update_count": 1
        }

    # Preserve immutable fields
    merged = {
        "tenant_id": current.get("tenant_id") or update.get("tenant_id"),
        "session_id": current.get("session_id") or update.get("session_id"),
        "run_id": update.get("run_id", current.get("run_id")),
        "created_at": current.get("created_at"),
        "last_updated": datetime.now(timezone.utc).isoformat(),
        "update_count": current.get("update_count", 0) + 1
    }

    # Merge dynamic fields
    for key in ["provider_name", "model_name", "retrieval_enabled", "context_window_size"]:
        if key in update:
            merged[key] = update[key]
        elif key in current:
            merged[key] = current[key]

    # Merge custom parameters
    current_custom = current.get("custom_params", {})
    update_custom = update.get("custom_params", {})
    if current_custom or update_custom:
        merged["custom_params"] = {**current_custom, **update_custom}

    return merged


def merge_retrieved_documents(current: List[Dict[str, Any]], update: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Custom reducer for retrieved documents that maintains uniqueness and freshness.

    Combines document lists while avoiding duplicates and maintaining
    relevance-based ordering.
    """
    if not current:
        return update

    if not update:
        return current

    # Create a map of existing documents by content hash or ID
    existing_docs = {}
    for doc in current:
        doc_id = doc.get("id") or hash(doc.get("content", ""))
        existing_docs[doc_id] = doc

    # Add new documents, updating existing ones if they have better scores
    for doc in update:
        doc_id = doc.get("id") or hash(doc.get("content", ""))

        if doc_id in existing_docs:
            # Keep document with higher score
            existing_score = existing_docs[doc_id].get("score", 0.0)
            new_score = doc.get("score", 0.0)

            if new_score > existing_score:
                existing_docs[doc_id] = doc
        else:
            existing_docs[doc_id] = doc

    # Sort by score (highest first) and limit to reasonable number
    sorted_docs = sorted(
        existing_docs.values(),
        key=lambda x: x.get("score", 0.0),
        reverse=True
    )

    return sorted_docs[:10]  # Limit to top 10 documents


class NativeContextState(TypedDict):
    """
    LangGraph-native state that integrates custom context management features.

    This state class uses LangGraph's native patterns (TypedDict, reducers)
    while providing all the enterprise context management capabilities.

    Key Design Principles:
    - Uses native LangGraph reducers for automatic state merging
    - Decomposes complex objects into simple, serializable fields
    - Maintains backward compatibility with existing context manager features
    - Provides type safety and IDE support
    """

    # Core LangGraph fields - use native reducers
    messages: Annotated[List[BaseMessage], add_messages]

    # Context management fields with custom reducers
    quality_scores: Annotated[Dict[str, Any], merge_quality_scores]
    context_metadata: Annotated[Dict[str, Any], merge_context_metadata]
    retrieved_documents: Annotated[List[Dict[str, Any]], merge_retrieved_documents]

    # Simple fields that use default override behavior
    tenant_id: str
    session_id: str
    run_id: str

    # Provider and retrieval state
    provider_name: str
    model_name: str
    retrieval_enabled: bool

    # Performance tracking
    token_count: Annotated[int, add]
    processing_time_ms: Annotated[float, add]


@dataclass
class StateBuilder:
    """
    Builder class for creating NativeContextState instances.

    Provides convenience methods for creating properly initialized state
    while ensuring all required fields are set correctly.
    """

    def __init__(self, tenant_id: str = "default"):
        self.tenant_id = tenant_id
        self.session_id = str(uuid.uuid4())
        self.run_id = str(uuid.uuid4())

    def create_initial_state(
        self,
        initial_message: str,
        provider_name: str = "ollama",
        model_name: str = "mistral",
        retrieval_enabled: bool = True
    ) -> NativeContextState:
        """
        Create initial state for a new conversation.

        Args:
            initial_message: The first user message
            provider_name: LLM provider to use
            model_name: Model name
            retrieval_enabled: Whether to enable document retrieval

        Returns:
            Properly initialized NativeContextState
        """
        # Create initial message
        if LANGCHAIN_AVAILABLE:
            messages = [HumanMessage(content=initial_message)]
        else:
            messages = [{"role": "user", "content": initial_message}]

        return NativeContextState(
            messages=messages,
            quality_scores={
                "grounding_score": 0.0,
                "relevance_score": 0.0,
                "confidence_score": 0.0,
                "calculation_count": 0,
                "last_updated": datetime.now(timezone.utc).isoformat(),
                "source": "initial"
            },
            context_metadata={
                "tenant_id": self.tenant_id,
                "session_id": self.session_id,
                "run_id": self.run_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "update_count": 1,
                "provider_name": provider_name,
                "model_name": model_name,
                "retrieval_enabled": retrieval_enabled,
                "context_window_size": 4000,
                "custom_params": {}
            },
            retrieved_documents=[],
            tenant_id=self.tenant_id,
            session_id=self.session_id,
            run_id=self.run_id,
            provider_name=provider_name,
            model_name=model_name,
            retrieval_enabled=retrieval_enabled,
            token_count=0,
            processing_time_ms=0.0
        )

    def update_with_context_package(
        self,
        state: NativeContextState,
        context_package: Any  # ContextPackage from original implementation
    ) -> Dict[str, Any]:
        """
        Update state with data from a legacy ContextPackage.

        This method provides backward compatibility by converting
        ContextPackage data into native state updates.

        Args:
            state: Current state
            context_package: Legacy ContextPackage object

        Returns:
            State update dictionary
        """
        if not context_package:
            return {}

        update = {}

        # Update quality scores
        if hasattr(context_package, 'grounding_score'):
            update["quality_scores"] = {
                "grounding_score": context_package.grounding_score,
                "relevance_score": getattr(context_package, 'relevance_score', 0.0),
                "confidence_score": getattr(context_package, 'confidence_score', 0.0),
                "source": "context_package"
            }

        # Update retrieved documents
        if hasattr(context_package, 'retrieved_documents'):
            docs = context_package.retrieved_documents
            if docs:
                formatted_docs = []
                for doc in docs:
                    if isinstance(doc, dict):
                        formatted_docs.append(doc)
                    else:
                        # Handle document objects
                        formatted_docs.append({
                            "content": getattr(doc, 'content', str(doc)),
                            "score": getattr(doc, 'score', 0.0),
                            "metadata": getattr(doc, 'metadata', {})
                        })
                update["retrieved_documents"] = formatted_docs

        # Update context metadata
        metadata_update = {}
        if hasattr(context_package, 'run_id'):
            metadata_update["run_id"] = context_package.run_id
        if hasattr(context_package, 'provider_info'):
            provider_info = context_package.provider_info
            if isinstance(provider_info, dict):
                metadata_update["provider_name"] = provider_info.get("name", "unknown")
                metadata_update["model_name"] = provider_info.get("default_model", "unknown")

        if metadata_update:
            update["context_metadata"] = metadata_update

        # Update token count
        if hasattr(context_package, 'token_count'):
            update["token_count"] = context_package.token_count

        return update


class StateCompatibilityLayer:
    """
    Compatibility layer for migrating from ContextualAgentState to NativeContextState.

    Provides methods to convert between state formats during migration.
    """

    @staticmethod
    def from_contextual_agent_state(old_state: Dict[str, Any]) -> NativeContextState:
        """
        Convert from ContextualAgentState to NativeContextState.

        Args:
            old_state: State in ContextualAgentState format

        Returns:
            Equivalent NativeContextState
        """
        # Extract context package data if present
        context_package = old_state.get("context_package")

        # Build quality scores
        quality_scores = {
            "grounding_score": old_state.get("grounding_score", 0.0),
            "relevance_score": old_state.get("relevance_score", 0.0),
            "confidence_score": old_state.get("confidence_score", 0.0),
            "calculation_count": 1,
            "last_updated": datetime.now(timezone.utc).isoformat(),
            "source": "migration"
        }

        # Build context metadata
        context_metadata = {
            "tenant_id": old_state.get("tenant_id", "default"),
            "session_id": old_state.get("session_id", str(uuid.uuid4())),
            "run_id": old_state.get("run_id", str(uuid.uuid4())),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "update_count": 1,
            "provider_name": old_state.get("provider_name", "unknown"),
            "model_name": old_state.get("model_name", "unknown"),
            "retrieval_enabled": old_state.get("retrieval_enabled", True)
        }

        return NativeContextState(
            messages=old_state.get("messages", []),
            quality_scores=quality_scores,
            context_metadata=context_metadata,
            retrieved_documents=old_state.get("retrieved_documents", []),
            tenant_id=old_state.get("tenant_id", "default"),
            session_id=old_state.get("session_id", str(uuid.uuid4())),
            run_id=old_state.get("run_id", str(uuid.uuid4())),
            provider_name=old_state.get("provider_name", "unknown"),
            model_name=old_state.get("model_name", "unknown"),
            retrieval_enabled=old_state.get("retrieval_enabled", True),
            token_count=old_state.get("token_count", 0),
            processing_time_ms=0.0
        )

    @staticmethod
    def to_contextual_agent_state(native_state: NativeContextState) -> Dict[str, Any]:
        """
        Convert from NativeContextState to ContextualAgentState format.

        Useful for backward compatibility during migration.

        Args:
            native_state: State in NativeContextState format

        Returns:
            Equivalent ContextualAgentState format
        """
        return {
            "messages": native_state["messages"],
            "tenant_id": native_state["tenant_id"],
            "session_id": native_state["session_id"],
            "run_id": native_state["run_id"],
            "grounding_score": native_state["quality_scores"].get("grounding_score", 0.0),
            "relevance_score": native_state["quality_scores"].get("relevance_score", 0.0),
            "confidence_score": native_state["quality_scores"].get("confidence_score", 0.0),
            "retrieved_documents": native_state["retrieved_documents"],
            "retrieval_enabled": native_state["retrieval_enabled"],
            "provider_name": native_state["provider_name"],
            "model_name": native_state["model_name"]
        }


# Example usage and testing
if __name__ == "__main__":
    # Create initial state
    builder = StateBuilder(tenant_id="test-tenant")
    state = builder.create_initial_state(
        initial_message="What's the weather like?",
        provider_name="ollama",
        model_name="mistral"
    )

    print("Initial state created:")
    print(f"Tenant: {state['tenant_id']}")
    print(f"Session: {state['session_id']}")
    print(f"Messages: {len(state['messages'])}")
    print(f"Quality scores: {state['quality_scores']}")

    # Test quality score merging
    quality_update = {
        "grounding_score": 0.8,
        "relevance_score": 0.9,
        "confidence_score": 0.85,
        "source": "retrieval_node"
    }

    merged_scores = merge_quality_scores(state["quality_scores"], quality_update)
    print(f"\nMerged quality scores: {merged_scores}")

    # Test document merging
    docs_update = [
        {
            "content": "San Francisco weather is foggy",
            "score": 0.9,
            "metadata": {"source": "weather_db"}
        },
        {
            "content": "Bay Area climate patterns",
            "score": 0.7,
            "metadata": {"source": "climate_db"}
        }
    ]

    merged_docs = merge_retrieved_documents(state["retrieved_documents"], docs_update)
    print(f"\nMerged documents: {len(merged_docs)} documents")
    for doc in merged_docs:
        print(f"  - {doc['content'][:50]}... (score: {doc['score']})")