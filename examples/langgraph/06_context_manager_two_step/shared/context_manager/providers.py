"""
Provider abstraction layer for LLM providers.

Provides a unified interface for different LLM providers including OpenRouter,
Ollama, OpenAI, and Anthropic with automatic fallback and cost optimization.
"""

import os
from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass
from enum import Enum
from pydantic import BaseModel

try:
    from langchain_openai import ChatOpenAI
except ImportError:
    ChatOpenAI = None


class ProviderType(str, Enum):
    """Supported LLM provider types."""
    OPENROUTER = "openrouter"
    OLLAMA = "ollama"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


class ModelCapability(str, Enum):
    """Model capabilities."""
    CHAT = "chat"
    STRUCTURED_OUTPUT = "structured_output"
    FUNCTION_CALLING = "function_calling"
    VISION = "vision"
    CODE = "code"


@dataclass
class ModelInfo:
    """Information about a specific model."""
    name: str
    provider: ProviderType
    capabilities: List[ModelCapability]
    max_tokens: int
    cost_per_1k_tokens: float = 0.0
    supports_streaming: bool = True


@dataclass
class ProviderConfig:
    """Configuration for a provider."""
    provider_type: ProviderType
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    default_model: str = ""
    max_retries: int = 3
    timeout: int = 30
    additional_params: Dict[str, Any] = None

    def __post_init__(self):
        if self.additional_params is None:
            self.additional_params = {}


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    def __init__(self, config: ProviderConfig):
        self.config = config
        self._client = None

    @abstractmethod
    def get_llm(self, model: Optional[str] = None, **kwargs):
        """Get an LLM instance for the specified model."""
        pass

    @abstractmethod
    def get_available_models(self) -> List[ModelInfo]:
        """Get list of available models for this provider."""
        pass

    @abstractmethod
    def test_connection(self) -> bool:
        """Test if the provider is accessible."""
        pass

    def get_model_info(self, model_name: str) -> Optional[ModelInfo]:
        """Get information about a specific model."""
        for model in self.get_available_models():
            if model.name == model_name:
                return model
        return None

    def estimate_cost(self, token_count: int, model_name: str) -> float:
        """Estimate cost for token usage."""
        model_info = self.get_model_info(model_name)
        if model_info:
            return (token_count / 1000) * model_info.cost_per_1k_tokens
        return 0.0


class OpenRouterProvider(LLMProvider):
    """OpenRouter provider implementation."""

    def __init__(self, config: ProviderConfig):
        super().__init__(config)
        if not config.api_key:
            config.api_key = os.getenv("OPENROUTER_API_KEY")
        if not config.base_url:
            config.base_url = "https://openrouter.ai/api/v1"

    def get_llm(self, model: Optional[str] = None, **kwargs):
        """Get ChatOpenAI instance configured for OpenRouter."""
        if not ChatOpenAI:
            raise ImportError("langchain_openai is required for OpenRouter provider")

        model = model or self.config.default_model or "deepseek/deepseek-chat"

        return ChatOpenAI(
            model=model,
            api_key=self.config.api_key,
            base_url=self.config.base_url,
            max_retries=self.config.max_retries,
            timeout=self.config.timeout,
            **self.config.additional_params,
            **kwargs
        )

    def get_available_models(self) -> List[ModelInfo]:
        """Get available OpenRouter models."""
        return [
            ModelInfo(
                name="deepseek/deepseek-chat",
                provider=ProviderType.OPENROUTER,
                capabilities=[ModelCapability.CHAT, ModelCapability.STRUCTURED_OUTPUT, ModelCapability.FUNCTION_CALLING],
                max_tokens=4096,
                cost_per_1k_tokens=0.0014
            ),
            ModelInfo(
                name="anthropic/claude-3-haiku",
                provider=ProviderType.OPENROUTER,
                capabilities=[ModelCapability.CHAT, ModelCapability.STRUCTURED_OUTPUT, ModelCapability.FUNCTION_CALLING],
                max_tokens=4096,
                cost_per_1k_tokens=0.0025
            ),
            ModelInfo(
                name="openai/gpt-4o-mini",
                provider=ProviderType.OPENROUTER,
                capabilities=[ModelCapability.CHAT, ModelCapability.STRUCTURED_OUTPUT, ModelCapability.FUNCTION_CALLING, ModelCapability.VISION],
                max_tokens=4096,
                cost_per_1k_tokens=0.0015
            ),
            ModelInfo(
                name="meta-llama/llama-3.2-3b-instruct:free",
                provider=ProviderType.OPENROUTER,
                capabilities=[ModelCapability.CHAT, ModelCapability.FUNCTION_CALLING],
                max_tokens=2048,
                cost_per_1k_tokens=0.0
            )
        ]

    def test_connection(self) -> bool:
        """Test OpenRouter connection."""
        try:
            llm = self.get_llm()
            # Try a minimal request
            response = llm.invoke("Hi")
            return bool(response)
        except Exception:
            return False


class OllamaProvider(LLMProvider):
    """Ollama provider implementation."""

    def __init__(self, config: ProviderConfig):
        super().__init__(config)
        if not config.base_url:
            config.base_url = "http://localhost:11434/v1"
        if not config.api_key:
            config.api_key = "ollama"  # Placeholder for local usage

    def get_llm(self, model: Optional[str] = None, **kwargs):
        """Get ChatOpenAI instance configured for Ollama."""
        if not ChatOpenAI:
            raise ImportError("langchain_openai is required for Ollama provider")

        model = model or self.config.default_model or "mistral"

        return ChatOpenAI(
            model=model,
            api_key=self.config.api_key,
            base_url=self.config.base_url,
            max_retries=self.config.max_retries,
            timeout=self.config.timeout,
            **self.config.additional_params,
            **kwargs
        )

    def get_available_models(self) -> List[ModelInfo]:
        """Get available Ollama models."""
        return [
            ModelInfo(
                name="mistral",
                provider=ProviderType.OLLAMA,
                capabilities=[ModelCapability.CHAT, ModelCapability.FUNCTION_CALLING],
                max_tokens=4096,
                cost_per_1k_tokens=0.0
            ),
            ModelInfo(
                name="llama3.2",
                provider=ProviderType.OLLAMA,
                capabilities=[ModelCapability.CHAT, ModelCapability.FUNCTION_CALLING],
                max_tokens=4096,
                cost_per_1k_tokens=0.0
            ),
            ModelInfo(
                name="gemma2",
                provider=ProviderType.OLLAMA,
                capabilities=[ModelCapability.CHAT, ModelCapability.FUNCTION_CALLING],
                max_tokens=4096,
                cost_per_1k_tokens=0.0
            ),
            ModelInfo(
                name="qwen2.5-coder",
                provider=ProviderType.OLLAMA,
                capabilities=[ModelCapability.CHAT, ModelCapability.FUNCTION_CALLING, ModelCapability.CODE],
                max_tokens=4096,
                cost_per_1k_tokens=0.0
            )
        ]

    def test_connection(self) -> bool:
        """Test Ollama connection."""
        try:
            llm = self.get_llm()
            response = llm.invoke("Hi")
            return bool(response)
        except Exception:
            return False


class OpenAIProvider(LLMProvider):
    """OpenAI provider implementation."""

    def __init__(self, config: ProviderConfig):
        super().__init__(config)
        if not config.api_key:
            config.api_key = os.getenv("OPENAI_API_KEY")

    def get_llm(self, model: Optional[str] = None, **kwargs):
        """Get ChatOpenAI instance for OpenAI."""
        if not ChatOpenAI:
            raise ImportError("langchain_openai is required for OpenAI provider")

        model = model or self.config.default_model or "gpt-4o-mini"

        return ChatOpenAI(
            model=model,
            api_key=self.config.api_key,
            max_retries=self.config.max_retries,
            timeout=self.config.timeout,
            **self.config.additional_params,
            **kwargs
        )

    def get_available_models(self) -> List[ModelInfo]:
        """Get available OpenAI models."""
        return [
            ModelInfo(
                name="gpt-4o",
                provider=ProviderType.OPENAI,
                capabilities=[ModelCapability.CHAT, ModelCapability.STRUCTURED_OUTPUT, ModelCapability.FUNCTION_CALLING, ModelCapability.VISION],
                max_tokens=4096,
                cost_per_1k_tokens=0.03
            ),
            ModelInfo(
                name="gpt-4o-mini",
                provider=ProviderType.OPENAI,
                capabilities=[ModelCapability.CHAT, ModelCapability.STRUCTURED_OUTPUT, ModelCapability.FUNCTION_CALLING, ModelCapability.VISION],
                max_tokens=4096,
                cost_per_1k_tokens=0.0015
            ),
            ModelInfo(
                name="gpt-3.5-turbo",
                provider=ProviderType.OPENAI,
                capabilities=[ModelCapability.CHAT, ModelCapability.FUNCTION_CALLING],
                max_tokens=4096,
                cost_per_1k_tokens=0.002
            )
        ]

    def test_connection(self) -> bool:
        """Test OpenAI connection."""
        try:
            llm = self.get_llm()
            response = llm.invoke("Hi")
            return bool(response)
        except Exception:
            return False


class ProviderManager:
    """
    Manager for LLM providers with fallback support and cost optimization.
    """

    def __init__(self):
        self._providers: Dict[str, LLMProvider] = {}
        self._fallback_chains: Dict[str, List[str]] = {}
        self._provider_health: Dict[str, bool] = {}

    def register_provider(self, name: str, provider: LLMProvider) -> None:
        """Register a provider."""
        self._providers[name] = provider
        self._provider_health[name] = True

    def set_fallback_chain(self, primary: str, fallbacks: List[str]) -> None:
        """Set fallback chain for a provider."""
        self._fallback_chains[primary] = fallbacks

    def get_provider(self, name: str) -> LLMProvider:
        """Get a provider by name."""
        if name not in self._providers:
            raise ValueError(f"Provider {name} not registered")
        return self._providers[name]

    def get_llm(self, provider_name: str, model: Optional[str] = None, **kwargs):
        """
        Get an LLM instance with fallback support.

        Args:
            provider_name: Primary provider name
            model: Model name
            **kwargs: Additional parameters for the LLM

        Returns:
            LLM instance from the first available provider
        """
        # Try primary provider first
        providers_to_try = [provider_name]

        # Add fallback providers if configured
        if provider_name in self._fallback_chains:
            providers_to_try.extend(self._fallback_chains[provider_name])

        for provider in providers_to_try:
            if provider in self._providers and self._provider_health.get(provider, True):
                try:
                    return self._providers[provider].get_llm(model, **kwargs)
                except Exception as e:
                    # Mark provider as unhealthy and try next
                    self._provider_health[provider] = False
                    continue

        # If all providers failed, raise an exception
        raise RuntimeError(f"All providers failed for {provider_name}")

    def get_provider_info(self, provider_name: str) -> Dict[str, Any]:
        """Get information about a provider."""
        if provider_name not in self._providers:
            return {"error": f"Provider {provider_name} not found"}

        provider = self._providers[provider_name]
        return {
            "name": provider_name,
            "type": provider.config.provider_type.value,
            "healthy": self._provider_health.get(provider_name, False),
            "available_models": [model.name for model in provider.get_available_models()],
            "default_model": provider.config.default_model
        }

    def health_check(self) -> Dict[str, bool]:
        """Check health of all providers."""
        health_status = {}
        for name, provider in self._providers.items():
            try:
                health_status[name] = provider.test_connection()
                self._provider_health[name] = health_status[name]
            except Exception:
                health_status[name] = False
                self._provider_health[name] = False

        return health_status

    def get_best_provider(
        self,
        capability: ModelCapability,
        cost_preference: str = "balanced"  # "low", "balanced", "performance"
    ) -> Optional[str]:
        """
        Get the best provider for a specific capability and cost preference.

        Args:
            capability: Required model capability
            cost_preference: Cost preference ("low", "balanced", "performance")

        Returns:
            Name of the best provider or None if none available
        """
        suitable_providers = []

        for name, provider in self._providers.items():
            if not self._provider_health.get(name, False):
                continue

            # Check if provider has models with the required capability
            for model in provider.get_available_models():
                if capability in model.capabilities:
                    suitable_providers.append((name, model))
                    break

        if not suitable_providers:
            return None

        # Sort by cost preference
        if cost_preference == "low":
            # Prefer free models first, then lowest cost
            suitable_providers.sort(key=lambda x: x[1].cost_per_1k_tokens)
        elif cost_preference == "performance":
            # Prefer highest cost (assuming better performance)
            suitable_providers.sort(key=lambda x: x[1].cost_per_1k_tokens, reverse=True)
        else:  # balanced
            # Prefer free models first, then balanced cost
            suitable_providers.sort(key=lambda x: (
                0 if x[1].cost_per_1k_tokens == 0 else x[1].cost_per_1k_tokens
            ))

        return suitable_providers[0][0]

    def estimate_cost(self, provider_name: str, model: str, token_count: int) -> float:
        """Estimate cost for a provider/model combination."""
        if provider_name not in self._providers:
            return 0.0
        return self._providers[provider_name].estimate_cost(token_count, model)

    @classmethod
    def create_default_manager(cls) -> "ProviderManager":
        """Create a provider manager with default providers configured."""
        manager = cls()

        # Register Ollama provider (local, free)
        ollama_config = ProviderConfig(
            provider_type=ProviderType.OLLAMA,
            default_model="mistral"
        )
        manager.register_provider("ollama", OllamaProvider(ollama_config))

        # Register OpenRouter provider if API key is available
        if os.getenv("OPENROUTER_API_KEY"):
            openrouter_config = ProviderConfig(
                provider_type=ProviderType.OPENROUTER,
                default_model="deepseek/deepseek-chat"
            )
            manager.register_provider("openrouter", OpenRouterProvider(openrouter_config))

        # Register OpenAI provider if API key is available
        if os.getenv("OPENAI_API_KEY"):
            openai_config = ProviderConfig(
                provider_type=ProviderType.OPENAI,
                default_model="gpt-4o-mini"
            )
            manager.register_provider("openai", OpenAIProvider(openai_config))

        # Set up fallback chains
        if "openrouter" in manager._providers:
            manager.set_fallback_chain("openrouter", ["ollama"])
        if "openai" in manager._providers:
            manager.set_fallback_chain("openai", ["ollama"])

        return manager