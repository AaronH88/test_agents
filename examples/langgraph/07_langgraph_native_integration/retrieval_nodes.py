"""
Graph-native retrieval nodes for LangGraph integration.

This module converts the custom retrieval engine into LangGraph nodes with
conditional routing, intelligent caching, and quality-based decision making.
"""

import time
import hashlib
from typing import Dict, Any, List, Optional, Union
from datetime import datetime, timezone, timedelta
from enum import Enum

from enhanced_state import NativeContextState

# Import from the original implementation (would be adjusted for actual import path)
try:
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', '06_context_manager_two_step'))
    from shared.context_manager.retrieval import (
        RetrievalEngine, RetrievalStrategy, RetrievalConfig
    )
    RETRIEVAL_ENGINE_AVAILABLE = True
except ImportError:
    RETRIEVAL_ENGINE_AVAILABLE = False
    RetrievalEngine = None
    RetrievalStrategy = None
    RetrievalConfig = None


class RetrievalDecision(str, Enum):
    """Decisions for retrieval routing."""
    RETRIEVE_SEMANTIC = "retrieve_semantic"
    RETRIEVE_HYBRID = "retrieve_hybrid"
    USE_CACHE = "use_cache"
    SKIP_RETRIEVAL = "skip_retrieval"
    GENERATE_RESPONSE = "generate_response"


class QueryAnalyzer:
    """
    Analyzes queries to determine optimal retrieval strategy.

    Provides intelligent routing decisions based on query characteristics,
    conversation context, and historical performance.
    """

    def __init__(self):
        self.entity_keywords = {
            "weather", "temperature", "climate", "forecast", "rain", "snow", "sunny"
        }
        self.factual_keywords = {
            "who", "what", "when", "where", "how", "definition", "explain"
        }
        self.conversational_keywords = {
            "thanks", "hello", "hi", "bye", "okay", "sure", "yes", "no"
        }

    def analyze_query(self, query: str, state: NativeContextState) -> Dict[str, Any]:
        """
        Analyze query characteristics for retrieval decisions.

        Args:
            query: User query
            state: Current conversation state

        Returns:
            Analysis results with recommendations
        """
        query_lower = query.lower()
        analysis = {
            "query_type": self._classify_query_type(query_lower),
            "entity_match": any(keyword in query_lower for keyword in self.entity_keywords),
            "needs_facts": any(keyword in query_lower for keyword in self.factual_keywords),
            "is_conversational": any(keyword in query_lower for keyword in self.conversational_keywords),
            "query_length": len(query.split()),
            "complexity_score": self._calculate_complexity(query_lower),
            "context_relevance": self._assess_context_relevance(query, state)
        }

        # Add retrieval recommendation
        analysis["retrieval_recommendation"] = self._recommend_retrieval_strategy(analysis, state)

        return analysis

    def _classify_query_type(self, query_lower: str) -> str:
        """Classify the type of query."""
        if any(keyword in query_lower for keyword in self.conversational_keywords):
            return "conversational"
        elif any(keyword in query_lower for keyword in self.factual_keywords):
            return "factual"
        elif any(keyword in query_lower for keyword in self.entity_keywords):
            return "entity_specific"
        else:
            return "general"

    def _calculate_complexity(self, query_lower: str) -> float:
        """Calculate query complexity score (0.0 to 1.0)."""
        factors = []

        # Length factor
        word_count = len(query_lower.split())
        factors.append(min(word_count / 20, 1.0))

        # Question complexity
        question_words = sum(1 for word in ["what", "how", "why", "when", "where"] if word in query_lower)
        factors.append(min(question_words / 2, 1.0))

        # Technical terms (simplified)
        technical_terms = sum(1 for word in query_lower.split() if len(word) > 8)
        factors.append(min(technical_terms / 3, 1.0))

        return sum(factors) / len(factors) if factors else 0.0

    def _assess_context_relevance(self, query: str, state: NativeContextState) -> float:
        """Assess how relevant the query is to existing context."""
        # Check recent messages for topic continuity
        recent_messages = state["messages"][-3:] if len(state["messages"]) > 1 else []

        if not recent_messages:
            return 0.0

        # Simple keyword overlap analysis
        query_words = set(query.lower().split())
        context_words = set()

        for msg in recent_messages:
            if hasattr(msg, 'content'):
                context_words.update(msg.content.lower().split())

        overlap = len(query_words.intersection(context_words))
        total_unique = len(query_words.union(context_words))

        return overlap / total_unique if total_unique > 0 else 0.0

    def _recommend_retrieval_strategy(
        self,
        analysis: Dict[str, Any],
        state: NativeContextState
    ) -> RetrievalDecision:
        """
        Recommend retrieval strategy based on analysis.

        Args:
            analysis: Query analysis results
            state: Current conversation state

        Returns:
            Recommended retrieval decision
        """
        # Skip retrieval for purely conversational queries
        if analysis["is_conversational"] and not analysis["needs_facts"]:
            return RetrievalDecision.SKIP_RETRIEVAL

        # Check cache first for repeated or similar queries
        if self._should_use_cache(state):
            return RetrievalDecision.USE_CACHE

        # Use hybrid retrieval for complex, factual queries
        if analysis["complexity_score"] > 0.6 and analysis["needs_facts"]:
            return RetrievalDecision.RETRIEVE_HYBRID

        # Use semantic retrieval for entity-specific or contextual queries
        if analysis["entity_match"] or analysis["context_relevance"] > 0.3:
            return RetrievalDecision.RETRIEVE_SEMANTIC

        # Default to semantic retrieval
        return RetrievalDecision.RETRIEVE_SEMANTIC

    def _should_use_cache(self, state: NativeContextState) -> bool:
        """Determine if cached results should be used."""
        # Check if we have recent retrieval results with high confidence
        quality_scores = state.get("quality_scores", {})
        confidence = quality_scores.get("confidence_score", 0.0)

        # Use cache if recent retrieval had high confidence
        if confidence > 0.8:
            last_updated = quality_scores.get("last_updated")
            if last_updated:
                try:
                    last_update_time = datetime.fromisoformat(last_updated.replace("Z", "+00:00"))
                    time_diff = datetime.now(timezone.utc) - last_update_time
                    # Use cache if updated within last 5 minutes
                    return time_diff < timedelta(minutes=5)
                except (ValueError, TypeError):
                    pass

        return False


class RetrievalCache:
    """
    Intelligent caching for retrieval results.

    Provides session-aware caching with cache invalidation based on
    context changes and time-based expiration.
    """

    def __init__(self, max_cache_size: int = 100, default_ttl: int = 300):
        self.max_cache_size = max_cache_size
        self.default_ttl = default_ttl  # 5 minutes default TTL

    def _generate_cache_key(self, query: str, tenant_id: str, context_hash: str) -> str:
        """Generate cache key for query and context."""
        combined = f"{tenant_id}:{query}:{context_hash}"
        return hashlib.md5(combined.encode()).hexdigest()

    def _generate_context_hash(self, state: NativeContextState) -> str:
        """Generate hash of relevant context for cache invalidation."""
        # Hash based on recent messages and session
        context_data = {
            "session_id": state["session_id"],
            "recent_messages": [
                getattr(msg, 'content', str(msg))[-100:]  # Last 100 chars of recent messages
                for msg in state["messages"][-3:]
            ],
            "retrieval_enabled": state["retrieval_enabled"]
        }
        context_str = str(sorted(context_data.items()))
        return hashlib.md5(context_str.encode()).hexdigest()[:8]

    def get_cached_results(
        self,
        query: str,
        state: NativeContextState
    ) -> Optional[Dict[str, Any]]:
        """
        Get cached retrieval results if available and valid.

        Args:
            query: User query
            state: Current conversation state

        Returns:
            Cached results if available, None otherwise
        """
        # For simplicity, we'll store cache in state
        # In production, this might use Redis or similar
        cache = state.get("retrieval_cache", {})
        context_hash = self._generate_context_hash(state)
        cache_key = self._generate_cache_key(query, state["tenant_id"], context_hash)

        if cache_key in cache:
            cached_entry = cache[cache_key]
            cached_time = datetime.fromisoformat(cached_entry["timestamp"])

            # Check if cache is still valid
            if datetime.now(timezone.utc) - cached_time < timedelta(seconds=self.default_ttl):
                return cached_entry["results"]

        return None

    def store_results(
        self,
        query: str,
        state: NativeContextState,
        results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Store retrieval results in cache.

        Args:
            query: User query
            state: Current conversation state
            results: Retrieval results to cache

        Returns:
            State update with cached results
        """
        cache = state.get("retrieval_cache", {})
        context_hash = self._generate_context_hash(state)
        cache_key = self._generate_cache_key(query, state["tenant_id"], context_hash)

        # Add to cache with timestamp
        cache[cache_key] = {
            "results": results,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "query": query,
            "context_hash": context_hash
        }

        # Limit cache size (simple LRU)
        if len(cache) > self.max_cache_size:
            # Remove oldest entries
            sorted_cache = sorted(
                cache.items(),
                key=lambda x: x[1]["timestamp"]
            )
            # Keep only the most recent entries
            cache = dict(sorted_cache[-self.max_cache_size:])

        return {"retrieval_cache": cache}


def create_query_analysis_node(query_analyzer: Optional[QueryAnalyzer] = None):
    """
    Create a query analysis node for LangGraph.

    Args:
        query_analyzer: Optional custom query analyzer

    Returns:
        LangGraph node function
    """
    analyzer = query_analyzer or QueryAnalyzer()

    def query_analysis_node(state: NativeContextState) -> Dict[str, Any]:
        """
        Analyze incoming query to determine retrieval strategy.

        This node examines the user's query and conversation context
        to make intelligent decisions about retrieval needs.
        """
        if not state["messages"]:
            return {"retrieval_decision": RetrievalDecision.SKIP_RETRIEVAL}

        # Get the current query
        current_message = state["messages"][-1]
        query = getattr(current_message, 'content', str(current_message))

        # Analyze the query
        analysis = analyzer.analyze_query(query, state)

        # Update state with analysis and decision
        return {
            "context_metadata": {
                "query_analysis": analysis,
                "retrieval_decision": analysis["retrieval_recommendation"],
                "analysis_timestamp": datetime.now(timezone.utc).isoformat()
            }
        }

    return query_analysis_node


def create_semantic_retrieval_node(
    retrieval_engine: Optional[RetrievalEngine] = None,
    retrieval_cache: Optional[RetrievalCache] = None
):
    """
    Create a semantic retrieval node for LangGraph.

    Args:
        retrieval_engine: Custom retrieval engine
        retrieval_cache: Custom cache implementation

    Returns:
        LangGraph node function
    """
    cache = retrieval_cache or RetrievalCache()

    def semantic_retrieval_node(state: NativeContextState) -> Dict[str, Any]:
        """
        Perform semantic document retrieval.

        This node handles semantic search with caching and quality scoring.
        """
        if not state["messages"]:
            return {}

        start_time = time.time()
        current_message = state["messages"][-1]
        query = getattr(current_message, 'content', str(current_message))

        # Check cache first
        cached_results = cache.get_cached_results(query, state)
        if cached_results:
            processing_time = (time.time() - start_time) * 1000

            return {
                **cached_results,
                "processing_time_ms": processing_time,
                "context_metadata": {
                    "retrieval_method": "cache",
                    "cache_hit": True
                }
            }

        # Perform semantic retrieval
        if not retrieval_engine:
            # Fallback: create mock results for demonstration
            mock_results = {
                "retrieved_documents": [
                    {
                        "content": f"Mock semantic result for: {query}",
                        "score": 0.8,
                        "metadata": {"source": "mock_semantic", "method": "semantic"}
                    }
                ],
                "quality_scores": {
                    "grounding_score": 0.7,
                    "relevance_score": 0.8,
                    "confidence_score": 0.75,
                    "source": "semantic_retrieval"
                }
            }
        else:
            # Use actual retrieval engine
            try:
                documents = retrieval_engine.retrieve(
                    query=query,
                    tenant_id=state["tenant_id"],
                    max_results=5,
                    strategy=RetrievalStrategy.SEMANTIC
                )

                # Calculate quality scores
                grounding_score = min(len(documents) / 5.0, 1.0)
                avg_score = sum(doc.get("score", 0.0) for doc in documents) / max(len(documents), 1)
                relevance_score = avg_score
                confidence_score = (grounding_score + relevance_score) / 2

                mock_results = {
                    "retrieved_documents": documents,
                    "quality_scores": {
                        "grounding_score": grounding_score,
                        "relevance_score": relevance_score,
                        "confidence_score": confidence_score,
                        "source": "semantic_retrieval"
                    }
                }
            except Exception as e:
                # Fallback on error
                mock_results = {
                    "retrieved_documents": [],
                    "quality_scores": {
                        "grounding_score": 0.0,
                        "relevance_score": 0.0,
                        "confidence_score": 0.0,
                        "source": "error",
                        "error": str(e)
                    }
                }

        processing_time = (time.time() - start_time) * 1000

        # Store in cache
        cache_update = cache.store_results(query, state, mock_results)

        # Return state updates
        return {
            **mock_results,
            **cache_update,
            "processing_time_ms": processing_time,
            "context_metadata": {
                "retrieval_method": "semantic",
                "cache_hit": False,
                "documents_found": len(mock_results["retrieved_documents"])
            }
        }

    return semantic_retrieval_node


def create_hybrid_retrieval_node(
    retrieval_engine: Optional[RetrievalEngine] = None,
    retrieval_cache: Optional[RetrievalCache] = None
):
    """
    Create a hybrid retrieval node for LangGraph.

    Args:
        retrieval_engine: Custom retrieval engine
        retrieval_cache: Custom cache implementation

    Returns:
        LangGraph node function
    """
    cache = retrieval_cache or RetrievalCache()

    def hybrid_retrieval_node(state: NativeContextState) -> Dict[str, Any]:
        """
        Perform hybrid document retrieval (semantic + keyword).

        This node combines semantic and keyword search for comprehensive results.
        """
        if not state["messages"]:
            return {}

        start_time = time.time()
        current_message = state["messages"][-1]
        query = getattr(current_message, 'content', str(current_message))

        # Check cache first
        cached_results = cache.get_cached_results(query, state)
        if cached_results:
            processing_time = (time.time() - start_time) * 1000

            return {
                **cached_results,
                "processing_time_ms": processing_time,
                "context_metadata": {
                    "retrieval_method": "cache",
                    "cache_hit": True
                }
            }

        # Perform hybrid retrieval
        if not retrieval_engine:
            # Fallback: create mock results for demonstration
            mock_results = {
                "retrieved_documents": [
                    {
                        "content": f"Mock hybrid semantic result for: {query}",
                        "score": 0.9,
                        "metadata": {"source": "mock_semantic", "method": "hybrid"}
                    },
                    {
                        "content": f"Mock hybrid keyword result for: {query}",
                        "score": 0.7,
                        "metadata": {"source": "mock_keyword", "method": "hybrid"}
                    }
                ],
                "quality_scores": {
                    "grounding_score": 0.8,
                    "relevance_score": 0.85,
                    "confidence_score": 0.82,
                    "source": "hybrid_retrieval"
                }
            }
        else:
            # Use actual retrieval engine
            try:
                documents = retrieval_engine.retrieve(
                    query=query,
                    tenant_id=state["tenant_id"],
                    max_results=5,
                    strategy=RetrievalStrategy.HYBRID
                )

                # Calculate enhanced quality scores for hybrid
                grounding_score = min(len(documents) / 5.0, 1.0) * 1.1  # Boost for hybrid
                avg_score = sum(doc.get("score", 0.0) for doc in documents) / max(len(documents), 1)
                relevance_score = min(avg_score * 1.05, 1.0)  # Slight boost for hybrid
                confidence_score = (grounding_score + relevance_score) / 2

                mock_results = {
                    "retrieved_documents": documents,
                    "quality_scores": {
                        "grounding_score": min(grounding_score, 1.0),
                        "relevance_score": relevance_score,
                        "confidence_score": confidence_score,
                        "source": "hybrid_retrieval"
                    }
                }
            except Exception as e:
                # Fallback on error
                mock_results = {
                    "retrieved_documents": [],
                    "quality_scores": {
                        "grounding_score": 0.0,
                        "relevance_score": 0.0,
                        "confidence_score": 0.0,
                        "source": "error",
                        "error": str(e)
                    }
                }

        processing_time = (time.time() - start_time) * 1000

        # Store in cache
        cache_update = cache.store_results(query, state, mock_results)

        # Return state updates
        return {
            **mock_results,
            **cache_update,
            "processing_time_ms": processing_time,
            "context_metadata": {
                "retrieval_method": "hybrid",
                "cache_hit": False,
                "documents_found": len(mock_results["retrieved_documents"])
            }
        }

    return hybrid_retrieval_node


def create_retrieval_router(state: NativeContextState) -> str:
    """
    Route to appropriate retrieval node based on analysis.

    This function implements the conditional routing logic for
    intelligent retrieval strategy selection.

    Args:
        state: Current conversation state

    Returns:
        Next node name for routing
    """
    # Get retrieval decision from context metadata
    context_metadata = state.get("context_metadata", {})
    decision = context_metadata.get("retrieval_decision", RetrievalDecision.RETRIEVE_SEMANTIC)

    # Route based on decision
    if decision == RetrievalDecision.SKIP_RETRIEVAL:
        return "generate_response"
    elif decision == RetrievalDecision.USE_CACHE:
        return "semantic_retrieval"  # Cache will be checked in retrieval node
    elif decision == RetrievalDecision.RETRIEVE_HYBRID:
        return "hybrid_retrieval"
    elif decision == RetrievalDecision.RETRIEVE_SEMANTIC:
        return "semantic_retrieval"
    else:
        # Default fallback
        return "semantic_retrieval"


def create_quality_assessment_node():
    """
    Create a quality assessment node that evaluates retrieval results.

    Returns:
        LangGraph node function
    """

    def quality_assessment_node(state: NativeContextState) -> Dict[str, Any]:
        """
        Assess the quality of retrieval results and decide next action.

        This node evaluates whether the retrieved results are sufficient
        for generating a high-quality response.
        """
        quality_scores = state.get("quality_scores", {})
        confidence_score = quality_scores.get("confidence_score", 0.0)
        retrieved_docs = state.get("retrieved_documents", [])

        # Determine if results are sufficient
        is_sufficient = (
            confidence_score >= 0.6 and  # Minimum confidence threshold
            len(retrieved_docs) > 0       # At least one document
        )

        # Create assessment
        assessment = {
            "results_sufficient": is_sufficient,
            "confidence_score": confidence_score,
            "document_count": len(retrieved_docs),
            "assessment_timestamp": datetime.now(timezone.utc).isoformat()
        }

        # Determine next action
        if is_sufficient:
            next_action = "generate_response"
        else:
            # If semantic failed, try hybrid
            last_method = state.get("context_metadata", {}).get("retrieval_method", "none")
            if last_method == "semantic":
                next_action = "hybrid_retrieval"
            else:
                # If hybrid also failed, proceed with what we have
                next_action = "generate_response"

        return {
            "context_metadata": {
                **state.get("context_metadata", {}),
                "quality_assessment": assessment,
                "next_action": next_action
            }
        }

    return quality_assessment_node


# Example usage and testing
if __name__ == "__main__":
    from enhanced_state import StateBuilder

    # Create test state
    builder = StateBuilder(tenant_id="test-tenant")
    state = builder.create_initial_state(
        initial_message="What's the weather like in San Francisco?",
        retrieval_enabled=True
    )

    print("Testing retrieval nodes...")

    # Test query analysis
    analyzer = QueryAnalyzer()
    analysis_node = create_query_analysis_node(analyzer)
    result = analysis_node(state)
    print(f"Query analysis result: {result}")

    # Test semantic retrieval
    semantic_node = create_semantic_retrieval_node()
    retrieval_result = semantic_node(state)
    print(f"Semantic retrieval result: {len(retrieval_result.get('retrieved_documents', []))} documents")

    # Test routing
    # First update state with analysis result
    updated_state = {**state, **result}
    route_decision = create_retrieval_router(updated_state)
    print(f"Routing decision: {route_decision}")

    # Test quality assessment
    quality_node = create_quality_assessment_node()
    # Update state with retrieval results
    state_with_retrieval = {**updated_state, **retrieval_result}
    quality_result = quality_node(state_with_retrieval)
    print(f"Quality assessment: {quality_result}")

    print("All retrieval nodes tested successfully!")