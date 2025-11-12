"""
Complete LangGraph-native integration example.

This module demonstrates the optimal integration of custom context management
features with LangGraph's native patterns, providing enterprise-grade capabilities
while maintaining full LangGraph compatibility.
"""

import os
import uuid
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone

try:
    from langchain_core.messages import HumanMessage, AIMessage
    from langgraph.graph import StateGraph, START, END
    from langgraph.checkpoint.sqlite import SqliteSaver
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    HumanMessage = None
    AIMessage = None
    StateGraph = None
    START = "START"
    END = "END"
    SqliteSaver = None

from enhanced_state import NativeContextState, StateBuilder
from enhanced_checkpointer import create_enhanced_checkpointer
from retrieval_nodes import (
    create_query_analysis_node,
    create_semantic_retrieval_node,
    create_hybrid_retrieval_node,
    create_retrieval_router,
    create_quality_assessment_node,
    QueryAnalyzer,
    RetrievalCache,
    RetrievalDecision
)
from provider_integration import (
    EnhancedProviderManager,
    create_provider_selection_node,
    create_llm_generation_node,
    ProviderSelectionStrategy
)
from observability_integration import (
    UnifiedObservabilityManager,
    ObservabilityLevel,
    TraceMetadata
)


class LangGraphNativeContextManager:
    """
    Complete LangGraph-native context management system.

    This class provides the main interface for the integrated system,
    combining all the enhanced components into a cohesive solution.
    """

    def __init__(
        self,
        tenant_id: str = "default",
        enable_retrieval: bool = True,
        enable_observability: bool = True,
        checkpointer_backend: str = "sqlite",
        checkpointer_conn_string: str = "enhanced_checkpoints.sqlite"
    ):
        """
        Initialize the native context manager.

        Args:
            tenant_id: Default tenant identifier
            enable_retrieval: Enable document retrieval capabilities
            enable_observability: Enable observability features
            checkpointer_backend: Backend for checkpointer ("sqlite" or "postgres")
            checkpointer_conn_string: Connection string for checkpointer
        """
        self.tenant_id = tenant_id
        self.enable_retrieval = enable_retrieval
        self.enable_observability = enable_observability

        # Initialize core components
        self._init_observability()
        self._init_provider_management()
        self._init_retrieval()
        self._init_checkpointer(checkpointer_backend, checkpointer_conn_string)

    def _init_observability(self):
        """Initialize observability system."""
        if self.enable_observability:
            self.observability = UnifiedObservabilityManager(
                level=ObservabilityLevel.STANDARD,
                enable_local_tracing=True,
                enable_otel=True,
                service_name="langgraph-native-context"
            )
        else:
            self.observability = None

    def _init_provider_management(self):
        """Initialize provider management."""
        self.provider_manager = EnhancedProviderManager()

    def _init_retrieval(self):
        """Initialize retrieval components."""
        if self.enable_retrieval:
            self.query_analyzer = QueryAnalyzer()
            self.retrieval_cache = RetrievalCache(max_cache_size=100)
        else:
            self.query_analyzer = None
            self.retrieval_cache = None

    def _init_checkpointer(self, backend: str, conn_string: str):
        """Initialize enhanced checkpointer."""
        try:
            self.checkpointer = create_enhanced_checkpointer(
                backend=backend,
                conn_string=conn_string,
                context_manager=self
            )
        except Exception as e:
            print(f"Warning: Could not initialize checkpointer: {e}")
            self.checkpointer = None

    def create_enhanced_graph(self) -> StateGraph:
        """
        Create the complete enhanced LangGraph workflow.

        Returns:
            StateGraph with all enhanced context management features
        """
        if not LANGGRAPH_AVAILABLE:
            raise ImportError("LangGraph is required for graph creation")

        # Create workflow
        workflow = StateGraph(NativeContextState)

        # Add nodes with observability enhancement
        if self.observability:
            # Use observability decorators
            workflow.add_node(
                "query_analysis",
                self.observability.create_node_decorator("query_analysis")(
                    create_query_analysis_node(self.query_analyzer)
                )
            )

            workflow.add_node(
                "provider_selection",
                self.observability.create_node_decorator("provider_selection")(
                    create_provider_selection_node(
                        self.provider_manager,
                        ProviderSelectionStrategy.HEALTH_BASED
                    )
                )
            )

            if self.enable_retrieval:
                workflow.add_node(
                    "semantic_retrieval",
                    self.observability.create_node_decorator("semantic_retrieval")(
                        create_semantic_retrieval_node(
                            retrieval_engine=None,  # Would integrate actual engine
                            retrieval_cache=self.retrieval_cache
                        )
                    )
                )

                workflow.add_node(
                    "hybrid_retrieval",
                    self.observability.create_node_decorator("hybrid_retrieval")(
                        create_hybrid_retrieval_node(
                            retrieval_engine=None,  # Would integrate actual engine
                            retrieval_cache=self.retrieval_cache
                        )
                    )
                )

                workflow.add_node(
                    "quality_assessment",
                    self.observability.create_node_decorator("quality_assessment")(
                        create_quality_assessment_node()
                    )
                )

            workflow.add_node(
                "llm_generation",
                self.observability.create_node_decorator("llm_generation")(
                    create_llm_generation_node(self.provider_manager)
                )
            )

        else:
            # Add nodes without observability
            workflow.add_node("query_analysis", create_query_analysis_node(self.query_analyzer))
            workflow.add_node(
                "provider_selection",
                create_provider_selection_node(
                    self.provider_manager,
                    ProviderSelectionStrategy.HEALTH_BASED
                )
            )

            if self.enable_retrieval:
                workflow.add_node(
                    "semantic_retrieval",
                    create_semantic_retrieval_node(None, self.retrieval_cache)
                )
                workflow.add_node(
                    "hybrid_retrieval",
                    create_hybrid_retrieval_node(None, self.retrieval_cache)
                )
                workflow.add_node("quality_assessment", create_quality_assessment_node())

            workflow.add_node("llm_generation", create_llm_generation_node(self.provider_manager))

        # Define workflow structure
        self._define_workflow_edges(workflow)

        # Compile with enhanced checkpointer
        if self.checkpointer:
            return workflow.compile(checkpointer=self.checkpointer)
        else:
            return workflow.compile()

    def _define_workflow_edges(self, workflow: StateGraph):
        """Define the workflow edges and routing logic."""
        # Start with query analysis
        workflow.add_edge(START, "query_analysis")

        # Provider selection after analysis
        workflow.add_edge("query_analysis", "provider_selection")

        if self.enable_retrieval:
            # Conditional routing based on retrieval decision
            workflow.add_conditional_edges(
                "provider_selection",
                create_retrieval_router,
                {
                    "semantic_retrieval": "semantic_retrieval",
                    "hybrid_retrieval": "hybrid_retrieval",
                    "generate_response": "llm_generation"
                }
            )

            # After retrieval, assess quality
            workflow.add_edge("semantic_retrieval", "quality_assessment")
            workflow.add_edge("hybrid_retrieval", "quality_assessment")

            # Quality assessment routes to generation or more retrieval
            workflow.add_conditional_edges(
                "quality_assessment",
                self._quality_assessment_router,
                {
                    "generate_response": "llm_generation",
                    "hybrid_retrieval": "hybrid_retrieval"
                }
            )
        else:
            # Direct to generation if no retrieval
            workflow.add_edge("provider_selection", "llm_generation")

        # End after generation
        workflow.add_edge("llm_generation", END)

    def _quality_assessment_router(self, state: NativeContextState) -> str:
        """Route based on quality assessment results."""
        context_metadata = state.get("context_metadata", {})
        assessment = context_metadata.get("quality_assessment", {})

        if assessment.get("results_sufficient", False):
            return "generate_response"
        else:
            # Try hybrid retrieval if we haven't already
            last_method = context_metadata.get("retrieval_method", "none")
            if last_method == "semantic":
                return "hybrid_retrieval"
            else:
                return "generate_response"  # Proceed with what we have

    def create_initial_state(
        self,
        message: str,
        tenant_id: Optional[str] = None,
        session_id: Optional[str] = None,
        run_id: Optional[str] = None
    ) -> NativeContextState:
        """
        Create initial state for a conversation.

        Args:
            message: Initial user message
            tenant_id: Tenant identifier (uses default if not provided)
            session_id: Session identifier (generates if not provided)
            run_id: Run identifier (generates if not provided)

        Returns:
            Initial state for the conversation
        """
        builder = StateBuilder(tenant_id or self.tenant_id)
        return builder.create_initial_state(
            initial_message=message,
            retrieval_enabled=self.enable_retrieval
        )

    def get_session_analytics(self, tenant_id: str, session_id: str) -> Dict[str, Any]:
        """
        Get analytics for a specific session.

        Args:
            tenant_id: Tenant identifier
            session_id: Session identifier

        Returns:
            Session analytics data
        """
        if not self.checkpointer or not hasattr(self.checkpointer, 'get_tenant_sessions'):
            return {"error": "Analytics not available"}

        try:
            sessions = self.checkpointer.get_tenant_sessions(tenant_id)
            for session in sessions:
                if session["session_id"] == session_id:
                    return session
            return {"error": "Session not found"}
        except Exception as e:
            return {"error": str(e)}

    def get_system_health(self) -> Dict[str, Any]:
        """
        Get overall system health status.

        Returns:
            System health information
        """
        health = {"status": "healthy", "components": {}}

        # Provider health
        try:
            provider_metrics = self.provider_manager.get_provider_metrics()
            health["components"]["providers"] = {
                "status": "healthy" if provider_metrics else "no_providers",
                "count": len(provider_metrics),
                "healthy_providers": len([
                    m for m in provider_metrics.values()
                    if hasattr(m, 'health_status') and m.health_status.value == "healthy"
                ])
            }
        except Exception as e:
            health["components"]["providers"] = {"status": "error", "error": str(e)}

        # Observability health
        if self.observability:
            try:
                obs_health = self.observability.get_health_status()
                health["components"]["observability"] = obs_health
            except Exception as e:
                health["components"]["observability"] = {"status": "error", "error": str(e)}

        # Checkpointer health
        if self.checkpointer:
            health["components"]["checkpointer"] = {"status": "healthy", "type": type(self.checkpointer).__name__}
        else:
            health["components"]["checkpointer"] = {"status": "disabled"}

        # Overall status
        component_statuses = [
            comp.get("status", "unknown")
            for comp in health["components"].values()
        ]

        if any(status == "error" for status in component_statuses):
            health["status"] = "degraded"
        elif all(status == "healthy" for status in component_statuses):
            health["status"] = "healthy"
        else:
            health["status"] = "degraded"

        health["timestamp"] = datetime.now(timezone.utc).isoformat()
        return health


def demonstrate_native_integration():
    """Demonstrate the complete native integration."""
    print("LangGraph Native Context Management Integration Demo")
    print("=" * 60)

    # Create context manager
    context_manager = LangGraphNativeContextManager(
        tenant_id="demo-tenant",
        enable_retrieval=True,
        enable_observability=True
    )

    print("✅ Context manager initialized")

    # Create enhanced graph
    try:
        graph = context_manager.create_enhanced_graph()
        print("✅ Enhanced graph created")
    except Exception as e:
        print(f"❌ Failed to create graph: {e}")
        return

    # Test queries
    test_queries = [
        "What's the weather like in San Francisco?",
        "Help me plan a website redesign project",
        "Tell me about Elon Musk's achievements",
        "How does the weather in LA compare to SF?"
    ]

    session_id = str(uuid.uuid4())

    for i, query in enumerate(test_queries, 1):
        print(f"\n{'-' * 40}")
        print(f"Query {i}: {query}")
        print(f"{'-' * 40}")

        try:
            # Create initial state
            state = context_manager.create_initial_state(
                message=query,
                session_id=session_id
            )

            # Create config for execution
            config = {
                "configurable": {
                    "thread_id": session_id,
                    "tenant_id": "demo-tenant"
                }
            }

            # Execute graph
            result = graph.invoke(state, config=config)

            # Print results
            print(f"✅ Query processed successfully")
            print(f"Messages: {len(result.get('messages', []))}")

            quality_scores = result.get("quality_scores", {})
            if quality_scores:
                print(f"Confidence: {quality_scores.get('confidence_score', 0.0):.2f}")
                print(f"Grounding: {quality_scores.get('grounding_score', 0.0):.2f}")

            retrieved_docs = result.get("retrieved_documents", [])
            print(f"Retrieved docs: {len(retrieved_docs)}")

            provider_name = result.get("provider_name", "unknown")
            print(f"Provider used: {provider_name}")

        except Exception as e:
            print(f"❌ Query failed: {e}")

    # Print system health
    print(f"\n{'=' * 60}")
    print("SYSTEM HEALTH")
    print("=" * 60)

    health = context_manager.get_system_health()
    print(f"Overall Status: {health['status']}")

    for component, status in health["components"].items():
        status_emoji = "✅" if status.get("status") == "healthy" else "⚠️"
        print(f"{status_emoji} {component}: {status.get('status', 'unknown')}")

    # Print session analytics
    print(f"\n{'=' * 60}")
    print("SESSION ANALYTICS")
    print("=" * 60)

    analytics = context_manager.get_session_analytics("demo-tenant", session_id)
    if "error" not in analytics:
        print(f"Session ID: {session_id}")
        session_analytics = analytics.get("analytics", {})
        print(f"Messages: {session_analytics.get('message_count', 0)}")
        print(f"Avg Quality: {session_analytics.get('avg_quality_score', 0.0):.2f}")
        print(f"Retrieval Usage: {session_analytics.get('retrieval_usage', 0)}")
    else:
        print(f"Analytics error: {analytics['error']}")

    print(f"\n✅ Demo completed successfully!")


def main():
    """Main function for the native integration example."""
    try:
        demonstrate_native_integration()
    except KeyboardInterrupt:
        print("\n🛑 Demo interrupted by user")
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()