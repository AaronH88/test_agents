"""
Provider management integration with LangGraph's configurable alternatives.

This module integrates the custom ProviderManager with LangGraph's native
provider selection mechanisms while adding health-based selection and
automatic failover capabilities.
"""

import os
import time
import asyncio
from typing import Dict, Any, List, Optional, Union, Callable
from datetime import datetime, timezone, timedelta
from enum import Enum
from dataclasses import dataclass

from enhanced_state import NativeContextState

try:
    from langchain_core.runnables import ConfigurableField, RunnableConfig
    from langchain_core.language_models import BaseLanguageModel
    from langchain_openai import ChatOpenAI
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    ConfigurableField = None
    RunnableConfig = dict
    BaseLanguageModel = object
    ChatOpenAI = object

# Import from the original implementation (would be adjusted for actual import path)
try:
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', '06_context_manager_two_step'))
    from shared.context_manager.providers import (
        ProviderManager, LLMProvider, ProviderConfig, ProviderType
    )
    PROVIDER_MANAGER_AVAILABLE = True
except ImportError:
    PROVIDER_MANAGER_AVAILABLE = False
    ProviderManager = None
    LLMProvider = None
    ProviderConfig = None
    ProviderType = None


class ProviderSelectionStrategy(str, Enum):
    """Strategies for provider selection."""
    HEALTH_BASED = "health_based"
    COST_OPTIMIZED = "cost_optimized"
    PERFORMANCE_OPTIMIZED = "performance_optimized"
    ROUND_ROBIN = "round_robin"
    MANUAL = "manual"


class ProviderHealth(str, Enum):
    """Provider health states."""
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    UNKNOWN = "unknown"


@dataclass
class ProviderMetrics:
    """Metrics for a specific provider."""
    provider_name: str
    health_status: ProviderHealth
    avg_response_time_ms: float
    success_rate: float
    cost_per_1k_tokens: float
    last_health_check: datetime
    consecutive_failures: int
    total_requests: int

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            "provider_name": self.provider_name,
            "health_status": self.health_status.value,
            "avg_response_time_ms": self.avg_response_time_ms,
            "success_rate": self.success_rate,
            "cost_per_1k_tokens": self.cost_per_1k_tokens,
            "last_health_check": self.last_health_check.isoformat(),
            "consecutive_failures": self.consecutive_failures,
            "total_requests": self.total_requests
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ProviderMetrics':
        """Create from dictionary."""
        return cls(
            provider_name=data["provider_name"],
            health_status=ProviderHealth(data["health_status"]),
            avg_response_time_ms=data["avg_response_time_ms"],
            success_rate=data["success_rate"],
            cost_per_1k_tokens=data["cost_per_1k_tokens"],
            last_health_check=datetime.fromisoformat(data["last_health_check"]),
            consecutive_failures=data["consecutive_failures"],
            total_requests=data["total_requests"]
        )


class EnhancedProviderManager:
    """
    Enhanced provider manager that integrates with LangGraph's configurable alternatives.

    Combines the custom ProviderManager capabilities with LangGraph's native
    provider selection while adding health monitoring and intelligent failover.
    """

    def __init__(self, original_provider_manager=None):
        """
        Initialize enhanced provider manager.

        Args:
            original_provider_manager: Optional original ProviderManager instance
        """
        self.original_manager = original_provider_manager
        self.provider_metrics: Dict[str, ProviderMetrics] = {}
        self.selection_strategy = ProviderSelectionStrategy.HEALTH_BASED
        self.health_check_interval = 300  # 5 minutes
        self.last_health_check = datetime.min.replace(tzinfo=timezone.utc)

    def create_configurable_llm(
        self,
        default_provider: str = "ollama",
        fallback_providers: Optional[List[str]] = None
    ) -> BaseLanguageModel:
        """
        Create LLM with LangGraph's configurable alternatives and health-based selection.

        Args:
            default_provider: Default provider name
            fallback_providers: List of fallback providers

        Returns:
            Configurable LLM instance
        """
        if not LANGCHAIN_AVAILABLE:
            raise ImportError("LangChain is required for configurable alternatives")

        # Ensure health check is current
        self._ensure_health_check()

        # Get healthy providers
        healthy_providers = self._get_healthy_providers()

        if not healthy_providers:
            # Fallback to all configured providers if none are healthy
            healthy_providers = self._get_all_configured_providers()

        # Create alternatives dict
        alternatives = {}
        primary_llm = None

        for provider_name in healthy_providers:
            try:
                llm = self._create_llm_for_provider(provider_name)
                alternatives[provider_name] = llm

                # Set primary LLM to the first healthy provider or default
                if primary_llm is None or provider_name == default_provider:
                    primary_llm = llm
            except Exception as e:
                print(f"Failed to create LLM for provider {provider_name}: {e}")

        if primary_llm is None:
            raise RuntimeError("No healthy providers available")

        # Create configurable LLM with health-based alternatives
        if alternatives:
            return primary_llm.configurable_alternatives(
                ConfigurableField(id="llm_provider"),
                **alternatives
            )
        else:
            return primary_llm

    def _create_llm_for_provider(self, provider_name: str) -> BaseLanguageModel:
        """
        Create LLM instance for a specific provider.

        Args:
            provider_name: Provider name

        Returns:
            LLM instance for the provider
        """
        if self.original_manager and hasattr(self.original_manager, 'get_llm'):
            # Use original manager if available
            return self.original_manager.get_llm(provider_name)

        # Fallback implementation for demonstration
        if provider_name == "openai":
            return ChatOpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),
                model="gpt-4o-mini"
            )
        elif provider_name == "openrouter":
            return ChatOpenAI(
                api_key=os.getenv("OPENROUTER_API_KEY"),
                base_url="https://openrouter.ai/api/v1",
                model="deepseek/deepseek-chat"
            )
        elif provider_name == "ollama":
            return ChatOpenAI(
                api_key="ollama",  # Placeholder for Ollama
                base_url="http://localhost:11434/v1",
                model="mistral"
            )
        else:
            raise ValueError(f"Unknown provider: {provider_name}")

    def _get_healthy_providers(self) -> List[str]:
        """Get list of healthy providers."""
        healthy = []
        for provider_name, metrics in self.provider_metrics.items():
            if metrics.health_status == ProviderHealth.HEALTHY:
                healthy.append(provider_name)
        return healthy

    def _get_all_configured_providers(self) -> List[str]:
        """Get all configured providers."""
        # Default providers for demonstration
        configured = []

        if os.getenv("OPENROUTER_API_KEY"):
            configured.append("openrouter")
        if os.getenv("OPENAI_API_KEY"):
            configured.append("openai")
        # Ollama is always available locally
        configured.append("ollama")

        return configured

    def _ensure_health_check(self):
        """Ensure health check is current."""
        now = datetime.now(timezone.utc)
        if now - self.last_health_check > timedelta(seconds=self.health_check_interval):
            self._perform_health_check()
            self.last_health_check = now

    def _perform_health_check(self):
        """Perform health check on all providers."""
        providers = self._get_all_configured_providers()

        for provider_name in providers:
            try:
                # Test provider health
                start_time = time.time()
                llm = self._create_llm_for_provider(provider_name)

                # Simple health check - try to create an LLM instance
                # In a real implementation, this might make a test API call
                response_time = (time.time() - start_time) * 1000

                # Update or create metrics
                if provider_name in self.provider_metrics:
                    metrics = self.provider_metrics[provider_name]
                    metrics.health_status = ProviderHealth.HEALTHY
                    metrics.last_health_check = datetime.now(timezone.utc)
                    metrics.consecutive_failures = 0
                    # Update rolling average response time
                    metrics.avg_response_time_ms = (
                        metrics.avg_response_time_ms * 0.9 + response_time * 0.1
                    )
                else:
                    self.provider_metrics[provider_name] = ProviderMetrics(
                        provider_name=provider_name,
                        health_status=ProviderHealth.HEALTHY,
                        avg_response_time_ms=response_time,
                        success_rate=1.0,
                        cost_per_1k_tokens=0.001,  # Default cost
                        last_health_check=datetime.now(timezone.utc),
                        consecutive_failures=0,
                        total_requests=0
                    )

            except Exception as e:
                # Provider is unhealthy
                if provider_name in self.provider_metrics:
                    metrics = self.provider_metrics[provider_name]
                    metrics.health_status = ProviderHealth.UNHEALTHY
                    metrics.consecutive_failures += 1
                    metrics.last_health_check = datetime.now(timezone.utc)
                else:
                    self.provider_metrics[provider_name] = ProviderMetrics(
                        provider_name=provider_name,
                        health_status=ProviderHealth.UNHEALTHY,
                        avg_response_time_ms=10000,  # High latency for unhealthy
                        success_rate=0.0,
                        cost_per_1k_tokens=0.001,
                        last_health_check=datetime.now(timezone.utc),
                        consecutive_failures=1,
                        total_requests=0
                    )

    def get_provider_metrics(self) -> Dict[str, ProviderMetrics]:
        """Get current provider metrics."""
        self._ensure_health_check()
        return self.provider_metrics.copy()

    def select_optimal_provider(
        self,
        strategy: Optional[ProviderSelectionStrategy] = None,
        requirements: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Select optimal provider based on strategy and requirements.

        Args:
            strategy: Selection strategy to use
            requirements: Specific requirements (cost, latency, etc.)

        Returns:
            Selected provider name
        """
        strategy = strategy or self.selection_strategy
        requirements = requirements or {}

        self._ensure_health_check()
        healthy_providers = self._get_healthy_providers()

        if not healthy_providers:
            # Fallback to any available provider
            available = self._get_all_configured_providers()
            if available:
                return available[0]
            raise RuntimeError("No providers available")

        if strategy == ProviderSelectionStrategy.HEALTH_BASED:
            return self._select_by_health(healthy_providers)
        elif strategy == ProviderSelectionStrategy.COST_OPTIMIZED:
            return self._select_by_cost(healthy_providers)
        elif strategy == ProviderSelectionStrategy.PERFORMANCE_OPTIMIZED:
            return self._select_by_performance(healthy_providers)
        elif strategy == ProviderSelectionStrategy.ROUND_ROBIN:
            return self._select_round_robin(healthy_providers)
        else:
            return healthy_providers[0]

    def _select_by_health(self, providers: List[str]) -> str:
        """Select provider with best health metrics."""
        best_provider = providers[0]
        best_score = 0.0

        for provider_name in providers:
            if provider_name in self.provider_metrics:
                metrics = self.provider_metrics[provider_name]
                # Health score based on success rate and low failure count
                score = metrics.success_rate * (1.0 / (1.0 + metrics.consecutive_failures))
                if score > best_score:
                    best_score = score
                    best_provider = provider_name

        return best_provider

    def _select_by_cost(self, providers: List[str]) -> str:
        """Select provider with lowest cost."""
        best_provider = providers[0]
        best_cost = float('inf')

        for provider_name in providers:
            if provider_name in self.provider_metrics:
                metrics = self.provider_metrics[provider_name]
                if metrics.cost_per_1k_tokens < best_cost:
                    best_cost = metrics.cost_per_1k_tokens
                    best_provider = provider_name

        return best_provider

    def _select_by_performance(self, providers: List[str]) -> str:
        """Select provider with best performance."""
        best_provider = providers[0]
        best_performance = float('inf')

        for provider_name in providers:
            if provider_name in self.provider_metrics:
                metrics = self.provider_metrics[provider_name]
                # Performance score based on response time and success rate
                performance = metrics.avg_response_time_ms / max(metrics.success_rate, 0.1)
                if performance < best_performance:
                    best_performance = performance
                    best_provider = provider_name

        return best_provider

    def _select_round_robin(self, providers: List[str]) -> str:
        """Select provider using round-robin."""
        # Simple round-robin based on total requests
        min_requests = float('inf')
        selected_provider = providers[0]

        for provider_name in providers:
            if provider_name in self.provider_metrics:
                requests = self.provider_metrics[provider_name].total_requests
                if requests < min_requests:
                    min_requests = requests
                    selected_provider = provider_name

        return selected_provider

    def record_provider_usage(
        self,
        provider_name: str,
        success: bool,
        response_time_ms: float,
        token_count: int = 0
    ):
        """
        Record provider usage metrics.

        Args:
            provider_name: Provider name
            success: Whether the request succeeded
            response_time_ms: Response time in milliseconds
            token_count: Number of tokens used
        """
        if provider_name not in self.provider_metrics:
            # Initialize metrics if not present
            self.provider_metrics[provider_name] = ProviderMetrics(
                provider_name=provider_name,
                health_status=ProviderHealth.UNKNOWN,
                avg_response_time_ms=response_time_ms,
                success_rate=1.0 if success else 0.0,
                cost_per_1k_tokens=0.001,
                last_health_check=datetime.now(timezone.utc),
                consecutive_failures=0 if success else 1,
                total_requests=1
            )
        else:
            metrics = self.provider_metrics[provider_name]

            # Update metrics
            metrics.total_requests += 1

            # Update rolling average response time
            alpha = 0.1  # Learning rate for exponential moving average
            metrics.avg_response_time_ms = (
                metrics.avg_response_time_ms * (1 - alpha) + response_time_ms * alpha
            )

            # Update success rate
            metrics.success_rate = (
                metrics.success_rate * (metrics.total_requests - 1) +
                (1.0 if success else 0.0)
            ) / metrics.total_requests

            # Update failure count
            if success:
                metrics.consecutive_failures = 0
                # Improve health status if it was degraded
                if metrics.health_status == ProviderHealth.DEGRADED:
                    metrics.health_status = ProviderHealth.HEALTHY
            else:
                metrics.consecutive_failures += 1
                # Degrade health status if too many failures
                if metrics.consecutive_failures >= 3:
                    metrics.health_status = ProviderHealth.UNHEALTHY
                elif metrics.consecutive_failures >= 2:
                    metrics.health_status = ProviderHealth.DEGRADED


def create_provider_selection_node(
    enhanced_provider_manager: EnhancedProviderManager,
    strategy: ProviderSelectionStrategy = ProviderSelectionStrategy.HEALTH_BASED
):
    """
    Create a provider selection node for LangGraph.

    Args:
        enhanced_provider_manager: Enhanced provider manager instance
        strategy: Default selection strategy

    Returns:
        LangGraph node function
    """

    def provider_selection_node(state: NativeContextState) -> Dict[str, Any]:
        """
        Select optimal provider based on current conditions.

        This node analyzes the current context and selects the best
        available provider for the upcoming LLM operation.
        """
        # Determine requirements based on state
        requirements = {}

        # Consider quality requirements
        quality_scores = state.get("quality_scores", {})
        if quality_scores.get("confidence_score", 0.0) < 0.5:
            # Low confidence, prioritize accuracy (potentially more expensive providers)
            requirements["prefer_accuracy"] = True

        # Consider retrieval context
        retrieved_docs = state.get("retrieved_documents", [])
        if len(retrieved_docs) > 3:
            # Lots of context, may need larger context window
            requirements["large_context"] = True

        # Select optimal provider
        try:
            selected_provider = enhanced_provider_manager.select_optimal_provider(
                strategy=strategy,
                requirements=requirements
            )

            # Get provider metrics for context
            metrics = enhanced_provider_manager.get_provider_metrics()
            provider_metrics = metrics.get(selected_provider, {})

            return {
                "provider_name": selected_provider,
                "context_metadata": {
                    "provider_selection": {
                        "selected_provider": selected_provider,
                        "selection_strategy": strategy.value,
                        "selection_timestamp": datetime.now(timezone.utc).isoformat(),
                        "provider_health": provider_metrics.health_status.value if hasattr(provider_metrics, 'health_status') else "unknown",
                        "requirements": requirements
                    }
                }
            }

        except Exception as e:
            # Fallback to default provider
            return {
                "provider_name": "ollama",  # Safe fallback
                "context_metadata": {
                    "provider_selection": {
                        "selected_provider": "ollama",
                        "selection_strategy": "fallback",
                        "selection_timestamp": datetime.now(timezone.utc).isoformat(),
                        "error": str(e)
                    }
                }
            }

    return provider_selection_node


def create_llm_generation_node(enhanced_provider_manager: EnhancedProviderManager):
    """
    Create an LLM generation node with provider management.

    Args:
        enhanced_provider_manager: Enhanced provider manager instance

    Returns:
        LangGraph node function
    """

    def llm_generation_node(state: NativeContextState) -> Dict[str, Any]:
        """
        Generate LLM response with automatic provider management.

        This node handles LLM generation with automatic provider selection,
        health monitoring, and performance tracking.
        """
        if not state["messages"]:
            return {}

        start_time = time.time()
        provider_name = state.get("provider_name", "ollama")

        try:
            # Create configurable LLM
            llm = enhanced_provider_manager.create_configurable_llm(
                default_provider=provider_name
            )

            # Configure LLM with selected provider
            config = RunnableConfig(
                configurable={"llm_provider": provider_name}
            )

            # Generate response
            messages = state["messages"]
            response = llm.invoke(messages, config=config)

            # Record successful usage
            response_time = (time.time() - start_time) * 1000
            enhanced_provider_manager.record_provider_usage(
                provider_name=provider_name,
                success=True,
                response_time_ms=response_time,
                token_count=len(str(response))  # Simple token estimation
            )

            return {
                "messages": state["messages"] + [response],
                "processing_time_ms": response_time,
                "context_metadata": {
                    "llm_generation": {
                        "provider_used": provider_name,
                        "response_time_ms": response_time,
                        "success": True,
                        "timestamp": datetime.now(timezone.utc).isoformat()
                    }
                }
            }

        except Exception as e:
            # Record failed usage
            response_time = (time.time() - start_time) * 1000
            enhanced_provider_manager.record_provider_usage(
                provider_name=provider_name,
                success=False,
                response_time_ms=response_time
            )

            # Try to fail over to another provider
            try:
                backup_provider = enhanced_provider_manager.select_optimal_provider(
                    strategy=ProviderSelectionStrategy.HEALTH_BASED
                )

                if backup_provider != provider_name:
                    # Retry with backup provider
                    llm = enhanced_provider_manager.create_configurable_llm(
                        default_provider=backup_provider
                    )

                    config = RunnableConfig(
                        configurable={"llm_provider": backup_provider}
                    )

                    response = llm.invoke(state["messages"], config=config)

                    backup_response_time = (time.time() - start_time) * 1000
                    enhanced_provider_manager.record_provider_usage(
                        provider_name=backup_provider,
                        success=True,
                        response_time_ms=backup_response_time - response_time,
                        token_count=len(str(response))
                    )

                    return {
                        "messages": state["messages"] + [response],
                        "processing_time_ms": backup_response_time,
                        "provider_name": backup_provider,  # Update to backup provider
                        "context_metadata": {
                            "llm_generation": {
                                "primary_provider": provider_name,
                                "backup_provider": backup_provider,
                                "primary_error": str(e),
                                "response_time_ms": backup_response_time,
                                "success": True,
                                "failover": True,
                                "timestamp": datetime.now(timezone.utc).isoformat()
                            }
                        }
                    }

            except Exception as backup_error:
                # Both providers failed
                return {
                    "context_metadata": {
                        "llm_generation": {
                            "primary_provider": provider_name,
                            "primary_error": str(e),
                            "backup_error": str(backup_error),
                            "success": False,
                            "timestamp": datetime.now(timezone.utc).isoformat()
                        }
                    }
                }

            # Single provider failure
            return {
                "context_metadata": {
                    "llm_generation": {
                        "provider_used": provider_name,
                        "error": str(e),
                        "success": False,
                        "timestamp": datetime.now(timezone.utc).isoformat()
                    }
                }
            }

    return llm_generation_node


# Example usage and testing
if __name__ == "__main__":
    from enhanced_state import StateBuilder

    # Create enhanced provider manager
    enhanced_manager = EnhancedProviderManager()

    print("Testing provider integration...")

    # Test provider health check
    enhanced_manager._perform_health_check()
    metrics = enhanced_manager.get_provider_metrics()
    print(f"Provider metrics: {list(metrics.keys())}")

    # Test provider selection
    optimal_provider = enhanced_manager.select_optimal_provider(
        strategy=ProviderSelectionStrategy.HEALTH_BASED
    )
    print(f"Optimal provider: {optimal_provider}")

    # Test nodes
    builder = StateBuilder(tenant_id="test-tenant")
    state = builder.create_initial_state(
        initial_message="Hello, how are you?",
        provider_name="ollama"
    )

    # Test provider selection node
    selection_node = create_provider_selection_node(enhanced_manager)
    selection_result = selection_node(state)
    print(f"Provider selection result: {selection_result}")

    # Test configurable LLM creation
    try:
        configurable_llm = enhanced_manager.create_configurable_llm()
        print(f"Configurable LLM created: {type(configurable_llm)}")
    except Exception as e:
        print(f"Could not create configurable LLM: {e}")

    print("Provider integration tests completed!")