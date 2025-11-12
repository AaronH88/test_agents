"""
Configuration management for the context manager.

Provides centralized configuration loading and validation
with environment variable support and type safety.
"""

import os
from typing import Dict, Any, Optional, List, Union
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv


@dataclass
class ProviderConfig:
    """Configuration for LLM providers."""
    name: str
    provider_type: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    default_model: str = ""
    enabled: bool = True
    fallback_order: int = 0
    additional_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalConfig:
    """Configuration for document retrieval."""
    enabled: bool = True
    embedding_model: str = "all-MiniLM-L6-v2"
    vector_store_path: str = "./chroma_db"
    collection_name: str = "context_documents"
    chunk_size: int = 500
    chunk_overlap: int = 50
    max_chunks_per_doc: int = 100
    semantic_threshold: float = 0.7
    max_results: int = 5
    enable_tenant_isolation: bool = True


@dataclass
class HistoryConfig:
    """Configuration for conversation history."""
    max_messages: int = 50
    max_tokens: int = 4000
    max_sessions_per_tenant: int = 100
    session_timeout_hours: int = 24
    enable_summarization: bool = True
    enable_smart_truncation: bool = True


@dataclass
class ObservabilityConfig:
    """Configuration for observability."""
    enable_tracing: bool = True
    enable_metrics: bool = True
    log_level: str = "INFO"
    service_name: str = "context-manager"
    service_version: str = "0.1.0"
    environment: str = "development"
    enable_console_exporter: bool = True
    enable_otlp_exporter: bool = False
    otlp_endpoint: Optional[str] = None


@dataclass
class Config:
    """
    Main configuration class for the context manager.

    Provides centralized configuration with environment variable
    support and sensible defaults.
    """
    # Core settings
    tenant_id: str = "default"
    debug_mode: bool = False

    # Tuning profile settings (new)
    tuning_profile_name: Optional[str] = None
    tuning_profile_overrides: Dict[str, Any] = field(default_factory=dict)

    # Component configurations
    providers: List[ProviderConfig] = field(default_factory=list)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    history: HistoryConfig = field(default_factory=HistoryConfig)
    observability: ObservabilityConfig = field(default_factory=ObservabilityConfig)

    # Additional settings
    additional_settings: Dict[str, Any] = field(default_factory=dict)

    def get_provider_config(self, provider_name: str) -> Optional[ProviderConfig]:
        """Get configuration for a specific provider."""
        for provider in self.providers:
            if provider.name == provider_name:
                return provider
        return None

    def get_enabled_providers(self) -> List[ProviderConfig]:
        """Get list of enabled providers sorted by fallback order."""
        enabled = [p for p in self.providers if p.enabled]
        return sorted(enabled, key=lambda x: x.fallback_order)

    def get_tuning_profile(self) -> Optional['TuningProfile']:
        """
        Get the current tuning profile with any overrides applied.

        Returns:
            TuningProfile instance or None if no profile specified
        """
        if not self.tuning_profile_name:
            return None

        from .tuning_profiles import get_profile

        try:
            profile = get_profile(self.tuning_profile_name)

            # Apply any overrides
            if self.tuning_profile_overrides:
                profile_dict = profile.to_dict()
                profile_dict.update(self.tuning_profile_overrides)
                from .tuning_profiles import TuningProfile
                profile = TuningProfile.from_dict(profile_dict)

            return profile
        except Exception:
            return None

    def set_tuning_profile(self, profile_name: str, overrides: Optional[Dict[str, Any]] = None):
        """
        Set the tuning profile for this configuration.

        Args:
            profile_name: Name of the tuning profile to use
            overrides: Optional parameter overrides
        """
        self.tuning_profile_name = profile_name
        self.tuning_profile_overrides = overrides or {}

    def apply_tuning_profile_to_components(self):
        """
        Apply tuning profile settings to component configurations.
        This updates retrieval, history, and other configs based on the profile.
        """
        profile = self.get_tuning_profile()
        if not profile:
            return

        # Update retrieval configuration
        self.retrieval.chunk_size = profile.chunk_size
        self.retrieval.chunk_overlap = profile.chunk_overlap
        self.retrieval.semantic_threshold = profile.similarity_threshold
        self.retrieval.max_results = profile.max_results

        # Update history configuration
        self.history.max_messages = profile.max_history_messages
        self.history.max_tokens = profile.max_history_tokens
        self.history.enable_summarization = profile.enable_summarization

        # Apply additional profile-specific settings to additional_settings
        self.additional_settings.update({
            'tuning_profile': {
                'temperature': profile.temperature,
                'top_p': profile.top_p,
                'context_window_size': profile.context_window_size,
                'grounding_minimum': profile.grounding_minimum,
                'confidence_minimum': profile.confidence_minimum,
                'require_citations': profile.require_citations,
                'retrieval_strategy': profile.retrieval_strategy.value,
                'semantic_weight': profile.semantic_weight,
                'keyword_weight': profile.keyword_weight,
                'context_priority': profile.context_priority.value,
                'history_strategy': profile.history_strategy.value,
                'prompt_template': profile.prompt_template.value,
                'custom_parameters': profile.custom_parameters
            }
        })

    def validate(self) -> List[str]:
        """
        Validate configuration and return list of issues.

        Returns:
            List of validation error messages
        """
        issues = []

        # Check for at least one enabled provider
        enabled_providers = self.get_enabled_providers()
        if not enabled_providers:
            issues.append("No enabled providers configured")

        # Validate provider configurations
        for provider in self.providers:
            if provider.enabled and not provider.provider_type:
                issues.append(f"Provider {provider.name} missing provider_type")

            if provider.provider_type in ["openrouter", "openai", "anthropic"]:
                if not provider.api_key:
                    issues.append(f"Provider {provider.name} requires API key")

        # Validate paths
        if self.retrieval.enabled:
            vector_store_path = Path(self.retrieval.vector_store_path)
            try:
                vector_store_path.parent.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                issues.append(f"Cannot create vector store directory: {e}")

        # Validate numeric ranges
        if self.history.max_messages <= 0:
            issues.append("max_messages must be positive")

        if self.history.max_tokens <= 0:
            issues.append("max_tokens must be positive")

        if self.retrieval.chunk_size <= 0:
            issues.append("chunk_size must be positive")

        return issues


def load_config(config_path: Optional[str] = None, env_file: Optional[str] = None) -> Config:
    """
    Load configuration from environment variables and optional config file.

    Args:
        config_path: Path to configuration file (not implemented yet)
        env_file: Path to .env file to load

    Returns:
        Configuration instance
    """
    # Load environment variables
    if env_file and Path(env_file).exists():
        load_dotenv(env_file)
    else:
        # Try to load from current directory
        load_dotenv()

    # Build provider configurations from environment
    providers = []

    # Ollama provider (always available)
    ollama_config = ProviderConfig(
        name="ollama",
        provider_type="ollama",
        api_key="ollama",  # Placeholder for local usage
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        default_model=os.getenv("OLLAMA_DEFAULT_MODEL", "mistral"),
        enabled=os.getenv("OLLAMA_ENABLED", "true").lower() == "true",
        fallback_order=int(os.getenv("OLLAMA_FALLBACK_ORDER", "999"))  # Last fallback
    )
    providers.append(ollama_config)

    # OpenRouter provider
    openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
    if openrouter_api_key:
        openrouter_config = ProviderConfig(
            name="openrouter",
            provider_type="openrouter",
            api_key=openrouter_api_key,
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            default_model=os.getenv("OPENROUTER_DEFAULT_MODEL", "deepseek/deepseek-chat"),
            enabled=os.getenv("OPENROUTER_ENABLED", "true").lower() == "true",
            fallback_order=int(os.getenv("OPENROUTER_FALLBACK_ORDER", "1"))
        )
        providers.append(openrouter_config)

    # OpenAI provider
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if openai_api_key:
        openai_config = ProviderConfig(
            name="openai",
            provider_type="openai",
            api_key=openai_api_key,
            base_url=os.getenv("OPENAI_BASE_URL"),
            default_model=os.getenv("OPENAI_DEFAULT_MODEL", "gpt-4o-mini"),
            enabled=os.getenv("OPENAI_ENABLED", "true").lower() == "true",
            fallback_order=int(os.getenv("OPENAI_FALLBACK_ORDER", "2"))
        )
        providers.append(openai_config)

    # Anthropic provider
    anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
    if anthropic_api_key:
        anthropic_config = ProviderConfig(
            name="anthropic",
            provider_type="anthropic",
            api_key=anthropic_api_key,
            default_model=os.getenv("ANTHROPIC_DEFAULT_MODEL", "claude-3-haiku-20240307"),
            enabled=os.getenv("ANTHROPIC_ENABLED", "true").lower() == "true",
            fallback_order=int(os.getenv("ANTHROPIC_FALLBACK_ORDER", "3"))
        )
        providers.append(anthropic_config)

    # Build retrieval configuration
    retrieval_config = RetrievalConfig(
        enabled=os.getenv("RETRIEVAL_ENABLED", "true").lower() == "true",
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        vector_store_path=os.getenv("VECTOR_STORE_PATH", "./chroma_db"),
        collection_name=os.getenv("COLLECTION_NAME", "context_documents"),
        chunk_size=int(os.getenv("CHUNK_SIZE", "500")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "50")),
        max_chunks_per_doc=int(os.getenv("MAX_CHUNKS_PER_DOC", "100")),
        semantic_threshold=float(os.getenv("SEMANTIC_THRESHOLD", "0.7")),
        max_results=int(os.getenv("MAX_RETRIEVAL_RESULTS", "5")),
        enable_tenant_isolation=os.getenv("ENABLE_TENANT_ISOLATION", "true").lower() == "true"
    )

    # Build history configuration
    history_config = HistoryConfig(
        max_messages=int(os.getenv("MAX_MESSAGES", "50")),
        max_tokens=int(os.getenv("MAX_TOKENS", "4000")),
        max_sessions_per_tenant=int(os.getenv("MAX_SESSIONS_PER_TENANT", "100")),
        session_timeout_hours=int(os.getenv("SESSION_TIMEOUT_HOURS", "24")),
        enable_summarization=os.getenv("ENABLE_SUMMARIZATION", "true").lower() == "true",
        enable_smart_truncation=os.getenv("ENABLE_SMART_TRUNCATION", "true").lower() == "true"
    )

    # Build observability configuration
    observability_config = ObservabilityConfig(
        enable_tracing=os.getenv("ENABLE_TRACING", "true").lower() == "true",
        enable_metrics=os.getenv("ENABLE_METRICS", "true").lower() == "true",
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        service_name=os.getenv("SERVICE_NAME", "context-manager"),
        service_version=os.getenv("SERVICE_VERSION", "0.1.0"),
        environment=os.getenv("ENVIRONMENT", "development"),
        enable_console_exporter=os.getenv("ENABLE_CONSOLE_EXPORTER", "true").lower() == "true",
        enable_otlp_exporter=os.getenv("ENABLE_OTLP_EXPORTER", "false").lower() == "true",
        otlp_endpoint=os.getenv("OTLP_ENDPOINT")
    )

    # Build main configuration
    config = Config(
        tenant_id=os.getenv("TENANT_ID", "default"),
        debug_mode=os.getenv("DEBUG_MODE", "false").lower() == "true",
        tuning_profile_name=os.getenv("TUNING_PROFILE", None),
        providers=providers,
        retrieval=retrieval_config,
        history=history_config,
        observability=observability_config
    )

    # Apply tuning profile if specified
    if config.tuning_profile_name:
        config.apply_tuning_profile_to_components()

    return config


def create_example_env_file(output_path: str = ".env.example") -> None:
    """
    Create an example .env file with all available configuration options.

    Args:
        output_path: Path to write the example file
    """
    env_content = """# Context Manager Configuration

# Core Settings
TENANT_ID=default
DEBUG_MODE=false

# Tuning Profile Configuration
# Available profiles: knowledge_heavy, precision_critical, conversational, creative
TUNING_PROFILE=conversational

# OpenRouter Configuration (Optional)
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_DEFAULT_MODEL=deepseek/deepseek-chat
OPENROUTER_ENABLED=true
OPENROUTER_FALLBACK_ORDER=1

# OpenAI Configuration (Optional)
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_DEFAULT_MODEL=gpt-4o-mini
OPENAI_ENABLED=true
OPENAI_FALLBACK_ORDER=2

# Anthropic Configuration (Optional)
ANTHROPIC_API_KEY=your_anthropic_api_key_here
ANTHROPIC_DEFAULT_MODEL=claude-3-haiku-20240307
ANTHROPIC_ENABLED=true
ANTHROPIC_FALLBACK_ORDER=3

# Ollama Configuration (Local)
OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_DEFAULT_MODEL=mistral
OLLAMA_ENABLED=true
OLLAMA_FALLBACK_ORDER=999

# Retrieval Configuration
RETRIEVAL_ENABLED=true
EMBEDDING_MODEL=all-MiniLM-L6-v2
VECTOR_STORE_PATH=./chroma_db
COLLECTION_NAME=context_documents
CHUNK_SIZE=500
CHUNK_OVERLAP=50
MAX_CHUNKS_PER_DOC=100
SEMANTIC_THRESHOLD=0.7
MAX_RETRIEVAL_RESULTS=5
ENABLE_TENANT_ISOLATION=true

# History Configuration
MAX_MESSAGES=50
MAX_TOKENS=4000
MAX_SESSIONS_PER_TENANT=100
SESSION_TIMEOUT_HOURS=24
ENABLE_SUMMARIZATION=true
ENABLE_SMART_TRUNCATION=true

# Observability Configuration
ENABLE_TRACING=true
ENABLE_METRICS=true
LOG_LEVEL=INFO
SERVICE_NAME=context-manager
SERVICE_VERSION=0.1.0
ENVIRONMENT=development
ENABLE_CONSOLE_EXPORTER=true
ENABLE_OTLP_EXPORTER=false
OTLP_ENDPOINT=
"""

    with open(output_path, 'w') as f:
        f.write(env_content.strip())


def get_config_summary(config: Config) -> Dict[str, Any]:
    """
    Get a summary of the current configuration.

    Args:
        config: Configuration instance

    Returns:
        Configuration summary
    """
    return {
        "tenant_id": config.tenant_id,
        "debug_mode": config.debug_mode,
        "enabled_providers": [p.name for p in config.get_enabled_providers()],
        "retrieval_enabled": config.retrieval.enabled,
        "embedding_model": config.retrieval.embedding_model,
        "max_messages": config.history.max_messages,
        "max_tokens": config.history.max_tokens,
        "tracing_enabled": config.observability.enable_tracing,
        "metrics_enabled": config.observability.enable_metrics,
        "log_level": config.observability.log_level,
        "validation_issues": config.validate()
    }