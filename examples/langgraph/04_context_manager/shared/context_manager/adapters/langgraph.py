"""
LangGraph adapter for the context manager.

Provides seamless integration with LangGraph workflows including
state enhancement, node wrappers, and graph monitoring.
"""

from typing import Dict, List, Any, Optional, TypedDict, Callable, Union
from dataclasses import dataclass
from datetime import datetime, timezone
import uuid

try:
    from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
    from langgraph.graph import StateGraph, END
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    BaseMessage = Any
    StateGraph = Any
    END = "END"

from ..core import ContextManager, ContextPackage, ContextConfig
from ..providers import ProviderManager


class ContextualAgentState(TypedDict):
    """
    Enhanced agent state that includes context management.

    This extends the basic agent state with context manager integration
    while maintaining compatibility with existing LangGraph patterns.
    """
    # Core LangGraph fields
    messages: List[BaseMessage]

    # Context manager fields
    context_package: Optional[ContextPackage]
    tenant_id: str
    session_id: str
    run_id: str

    # Quality metrics
    grounding_score: float
    relevance_score: float
    confidence_score: float

    # Retrieval information
    retrieved_documents: List[Dict[str, Any]]
    retrieval_enabled: bool

    # Provider information
    provider_name: str
    model_name: str

    # Structured output from agents
    structured_response: Optional[Any]


@dataclass
class NodeConfig:
    """Configuration for context-enhanced nodes."""
    enable_retrieval: bool = True
    enable_history: bool = True
    enable_tracing: bool = True
    provider_name: Optional[str] = None
    model_name: Optional[str] = None
    temperature: float = 0.1
    additional_context: Optional[Dict[str, Any]] = None


class LangGraphAdapter:
    """
    Adapter for integrating context manager with LangGraph workflows.

    Provides utilities for enhancing LangGraph states and nodes with
    context management capabilities.
    """

    def __init__(self, context_manager: Optional[ContextManager] = None):
        """
        Initialize the LangGraph adapter.

        Args:
            context_manager: Context manager instance (creates default if not provided)
        """
        self.context_manager = context_manager or ContextManager()

    def create_enhanced_state(
        self,
        initial_message: str,
        tenant_id: str = "default",
        session_id: Optional[str] = None,
        run_id: Optional[str] = None,
        **kwargs
    ) -> ContextualAgentState:
        """
        Create an enhanced agent state with context management.

        Args:
            initial_message: Initial user message
            tenant_id: Tenant identifier
            session_id: Session identifier (generates if not provided)
            run_id: Run identifier (generates if not provided)
            **kwargs: Additional state fields

        Returns:
            Enhanced agent state with context
        """
        # Generate IDs if not provided
        session_id = session_id or str(uuid.uuid4())
        run_id = run_id or str(uuid.uuid4())

        # Build context package
        context_package = self.context_manager.build_context(
            query=initial_message,
            tenant_id=tenant_id,
            session_id=session_id,
            run_id=run_id
        )

        # Convert context messages to LangGraph format
        messages = []
        if LANGGRAPH_AVAILABLE:
            for msg in context_package.messages:
                if msg["role"] == "user":
                    messages.append(HumanMessage(content=msg["content"]))
                elif msg["role"] == "assistant":
                    messages.append(AIMessage(content=msg["content"]))

        # Create enhanced state
        state = ContextualAgentState(
            messages=messages,
            context_package=context_package,
            tenant_id=tenant_id,
            session_id=session_id,
            run_id=run_id,
            grounding_score=context_package.grounding_score,
            relevance_score=context_package.relevance_score,
            confidence_score=context_package.confidence_score,
            retrieved_documents=context_package.retrieved_documents,
            retrieval_enabled=True,
            provider_name=context_package.provider_info.get("name", "unknown"),
            model_name=context_package.provider_info.get("default_model", "unknown")
        )

        # Add any additional fields
        for key, value in kwargs.items():
            if key not in state:
                state[key] = value

        return state

    def enhance_node(
        self,
        node_func: Callable[[ContextualAgentState], Dict[str, Any]],
        config: Optional[NodeConfig] = None
    ) -> Callable[[ContextualAgentState], Dict[str, Any]]:
        """
        Enhance a LangGraph node with context management capabilities.

        Args:
            node_func: Original node function
            config: Configuration for the enhanced node

        Returns:
            Enhanced node function with context management
        """
        config = config or NodeConfig()

        def enhanced_node(state: ContextualAgentState) -> Dict[str, Any]:
            """Enhanced node with context management."""
            # Start tracing if enabled
            with self.context_manager.observability.trace_context(
                f"node_{node_func.__name__}",
                {
                    "tenant_id": state["tenant_id"],
                    "session_id": state["session_id"],
                    "run_id": state["run_id"],
                    "provider": state.get("provider_name"),
                    "model": state.get("model_name")
                }
            ) as trace:

                try:
                    # Update context if needed
                    if config.enable_retrieval and state.get("context_package"):
                        # Refresh context for current interaction
                        current_query = self._extract_current_query(state["messages"])
                        if current_query:
                            updated_context = self.context_manager.build_context(
                                query=current_query,
                                tenant_id=state["tenant_id"],
                                session_id=state["session_id"],
                                run_id=state["run_id"],
                                additional_context=config.additional_context
                            )

                            # Update state with new context
                            state["context_package"] = updated_context
                            state["grounding_score"] = updated_context.grounding_score
                            state["relevance_score"] = updated_context.relevance_score
                            state["confidence_score"] = updated_context.confidence_score
                            state["retrieved_documents"] = updated_context.retrieved_documents

                    # Call original node function
                    result = node_func(state)

                    # Extract response for history update
                    if config.enable_history and "messages" in result:
                        new_messages = result["messages"]
                        if new_messages and len(new_messages) > len(state["messages"]):
                            # Get the new message (last one added)
                            new_message = new_messages[-1]
                            if hasattr(new_message, 'content'):
                                self.context_manager.update_history(
                                    context_package=state["context_package"],
                                    agent_response=new_message.content,
                                    metadata={
                                        "node_name": node_func.__name__,
                                        "run_id": state["run_id"],
                                        "provider": state.get("provider_name"),
                                        "model": state.get("model_name")
                                    }
                                )

                    # Update trace with metrics
                    if trace:
                        trace.set_attribute("confidence_score", state.get("confidence_score", 0.0))
                        trace.set_attribute("grounding_score", state.get("grounding_score", 0.0))
                        trace.set_attribute("retrieved_docs", len(state.get("retrieved_documents", [])))

                    return result

                except Exception as e:
                    if trace:
                        trace.set_status("error", str(e))
                    self.context_manager.observability.log_error(
                        f"Error in enhanced node {node_func.__name__}: {str(e)}"
                    )
                    raise

        # Preserve function metadata
        enhanced_node.__name__ = f"enhanced_{node_func.__name__}"
        enhanced_node.__doc__ = f"Context-enhanced version of {node_func.__name__}"

        return enhanced_node

    def create_context_routing_node(
        self,
        routing_logic: Dict[str, Callable[[ContextualAgentState], bool]]
    ) -> Callable[[ContextualAgentState], str]:
        """
        Create a routing node that makes decisions based on context.

        Args:
            routing_logic: Dictionary mapping destination nodes to condition functions

        Returns:
            Routing function for conditional edges
        """
        def context_router(state: ContextualAgentState) -> str:
            """Route based on context information."""
            with self.context_manager.observability.trace_context(
                "context_routing",
                {"tenant_id": state["tenant_id"], "session_id": state["session_id"]}
            ):

                # Evaluate routing conditions
                for destination, condition in routing_logic.items():
                    try:
                        if condition(state):
                            self.context_manager.observability.log_info(
                                f"Routing to {destination} based on context"
                            )
                            return destination
                    except Exception as e:
                        self.context_manager.observability.log_error(
                            f"Error in routing condition for {destination}: {str(e)}"
                        )

                # Default fallback
                return END

        return context_router

    def create_provider_selection_node(
        self,
        selection_strategy: str = "best_available"
    ) -> Callable[[ContextualAgentState], Dict[str, Any]]:
        """
        Create a node that selects the best provider based on context.

        Args:
            selection_strategy: Strategy for provider selection

        Returns:
            Provider selection node function
        """
        def provider_selection_node(state: ContextualAgentState) -> Dict[str, Any]:
            """Select optimal provider based on context and requirements."""
            with self.context_manager.observability.trace_context(
                "provider_selection",
                {"strategy": selection_strategy}
            ):

                current_provider = state.get("provider_name", "unknown")

                if selection_strategy == "best_available":
                    # Check provider health
                    health_status = self.context_manager.provider_manager.health_check()
                    healthy_providers = [name for name, healthy in health_status.items() if healthy]

                    if healthy_providers and current_provider not in healthy_providers:
                        # Switch to first healthy provider
                        new_provider = healthy_providers[0]
                        self.context_manager.observability.log_info(
                            f"Switching provider from {current_provider} to {new_provider}"
                        )

                        return {
                            "provider_name": new_provider,
                            "model_name": self.context_manager.provider_manager.get_provider_info(
                                new_provider
                            ).get("default_model", "unknown")
                        }

                elif selection_strategy == "cost_optimized":
                    # Select cheapest available provider
                    # This would require more sophisticated cost analysis
                    pass

                # No change needed
                return {}

        return provider_selection_node

    def wrap_graph(
        self,
        graph: StateGraph,
        auto_enhance_nodes: bool = True,
        global_config: Optional[NodeConfig] = None
    ) -> StateGraph:
        """
        Wrap an existing LangGraph graph with context management.

        Args:
            graph: Existing LangGraph StateGraph
            auto_enhance_nodes: Whether to automatically enhance all nodes
            global_config: Global configuration for all enhanced nodes

        Returns:
            Context-enhanced StateGraph
        """
        if not LANGGRAPH_AVAILABLE:
            raise ImportError("LangGraph is required for graph wrapping")

        global_config = global_config or NodeConfig()

        if auto_enhance_nodes:
            # This would require more advanced introspection of the graph
            # For now, we'll return the graph as-is with a warning
            self.context_manager.observability.log_warning(
                "Auto-enhancement not yet implemented. Manually enhance nodes using enhance_node()"
            )

        return graph

    def get_context_summary(self, state: ContextualAgentState) -> Dict[str, Any]:
        """
        Get a summary of the current context state.

        Args:
            state: Current agent state

        Returns:
            Context summary information
        """
        context_package = state.get("context_package")
        if not context_package:
            return {"error": "No context package available"}

        return {
            "session_info": {
                "tenant_id": state["tenant_id"],
                "session_id": state["session_id"],
                "run_id": state["run_id"]
            },
            "quality_metrics": {
                "grounding_score": state.get("grounding_score", 0.0),
                "relevance_score": state.get("relevance_score", 0.0),
                "confidence_score": state.get("confidence_score", 0.0)
            },
            "retrieval_info": {
                "document_count": len(state.get("retrieved_documents", [])),
                "retrieval_enabled": state.get("retrieval_enabled", False)
            },
            "provider_info": {
                "provider": state.get("provider_name", "unknown"),
                "model": state.get("model_name", "unknown")
            },
            "conversation_stats": {
                "message_count": len(state.get("messages", [])),
                "token_count": context_package.token_count if context_package else 0
            }
        }

    def _extract_current_query(self, messages: List[BaseMessage]) -> Optional[str]:
        """Extract the current user query from messages."""
        if not messages:
            return None

        # Find the last user message
        for message in reversed(messages):
            if hasattr(message, 'content') and hasattr(message, '__class__'):
                if LANGGRAPH_AVAILABLE and isinstance(message, HumanMessage):
                    return message.content
                elif hasattr(message, 'role') and message.role == "user":
                    return message.content

        return None

    def create_debug_node(self) -> Callable[[ContextualAgentState], Dict[str, Any]]:
        """Create a debug node that logs context information."""
        def debug_node(state: ContextualAgentState) -> Dict[str, Any]:
            """Debug node for logging context state."""
            summary = self.get_context_summary(state)

            self.context_manager.observability.log_info(
                f"Debug Context Summary: {summary}"
            )

            return {"debug_info": summary}

        return debug_node