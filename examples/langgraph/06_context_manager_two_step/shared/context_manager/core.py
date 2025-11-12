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

    # LLM Response (new)
    llm_response: Optional[str] = Field(default=None, description="Generated LLM response")
    response_metadata: Dict[str, Any] = Field(default_factory=dict, description="Response generation metadata")

    # Prompt and Context Information (new)
    final_prompt: Optional[str] = Field(default=None, description="Final prompt sent to LLM")
    context_sections: List[str] = Field(default_factory=list, description="Organized context sections")
    prompt_template_used: Optional[str] = Field(default=None, description="Prompt template type used")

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
    default_provider: str = "openrouter"  # Changed to openrouter as primary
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

    def __init__(self, config: Optional[ContextConfig] = None, tuning_profile: Optional['TuningProfile'] = None):
        """
        Initialize the ContextManager.

        Args:
            config: Configuration for the context manager
            tuning_profile: Optional tuning profile for behavior customization
        """
        self.config = config or ContextConfig()
        self.tuning_profile = tuning_profile

        # Initialize core components (order matters!)
        self.observability = ObservabilityManager(
            enable_tracing=self.config.enable_tracing,
            enable_metrics=self.config.enable_metrics,
            log_level=self.config.log_level
        )
        self.provider_manager = self._create_provider_manager()
        self.retrieval_engine = RetrievalEngine()
        self.history_manager = HistoryManager(
            max_messages=self.config.max_history_messages,
            max_tokens=self.config.max_tokens
        )

        # Plugin system
        self._plugins: Dict[str, Callable] = {}

        # Session tracking
        self._sessions: Dict[str, Dict[str, Any]] = {}

        # Apply tuning profile settings if provided
        if self.tuning_profile:
            self._apply_tuning_profile()

    def register_plugin(self, name: str, plugin: Callable) -> None:
        """
        Register a plugin for extending context manager functionality.

        Args:
            name: Plugin name
            plugin: Plugin function
        """
        self._plugins[name] = plugin
        self.observability.log_info(f"Registered plugin: {name}")

    def _apply_tuning_profile(self) -> None:
        """Apply tuning profile settings to the context manager components."""
        if not self.tuning_profile:
            return

        profile = self.tuning_profile

        # Update config with profile settings
        self.config.max_retrieved_docs = profile.max_results
        self.config.retrieval_threshold = profile.similarity_threshold
        self.config.max_history_messages = profile.max_history_messages
        self.config.max_tokens = profile.max_history_tokens

        # Update retrieval engine settings
        try:
            # Store profile-specific settings for retrieval
            self.retrieval_engine._profile_chunk_size = profile.chunk_size
            self.retrieval_engine._profile_chunk_overlap = profile.chunk_overlap
            self.retrieval_engine._profile_semantic_weight = profile.semantic_weight
            self.retrieval_engine._profile_keyword_weight = profile.keyword_weight
            self.retrieval_engine._profile_strategy = profile.retrieval_strategy
            self.retrieval_engine._profile_diversity_threshold = profile.diversity_threshold
        except Exception as e:
            self.observability.log_warning(f"Could not apply retrieval profile settings: {e}")

        # Update history manager settings
        try:
            self.history_manager.max_messages = profile.max_history_messages
            self.history_manager.max_tokens = profile.max_history_tokens
            # Store profile-specific settings for history
            self.history_manager._profile_strategy = profile.history_strategy
            self.history_manager._profile_recent_weight = profile.recent_message_weight
            self.history_manager._profile_enable_summarization = profile.enable_summarization
        except Exception as e:
            self.observability.log_warning(f"Could not apply history profile settings: {e}")

        # Store profile settings for use in scoring and context assembly
        self._profile_settings = {
            'grounding_minimum': profile.grounding_minimum,
            'relevance_minimum': profile.relevance_minimum,
            'confidence_minimum': profile.confidence_minimum,
            'context_window_size': profile.context_window_size,
            'context_priority': profile.context_priority,
            'require_citations': profile.require_citations,
            'fallback_on_low_confidence': profile.fallback_on_low_confidence,
            'grounding_score_weight': profile.grounding_score_weight,
            'relevance_score_weight': profile.relevance_score_weight,
            'confidence_score_weight': profile.confidence_score_weight,
            'temperature': profile.temperature,
            'top_p': profile.top_p,
            'prompt_template': profile.prompt_template,
            'custom_parameters': profile.custom_parameters
        }

        self.observability.log_info(f"Applied tuning profile: {profile.profile_name}")

    def set_tuning_profile(self, tuning_profile: 'TuningProfile') -> None:
        """
        Set a new tuning profile and apply its settings.

        Args:
            tuning_profile: The tuning profile to apply
        """
        self.tuning_profile = tuning_profile
        self._apply_tuning_profile()
        self.observability.log_info(f"Switched to tuning profile: {tuning_profile.profile_name}")

    def get_profile_settings(self) -> Dict[str, Any]:
        """
        Get current profile settings.

        Returns:
            Dictionary of current profile settings, or empty dict if no profile
        """
        if hasattr(self, '_profile_settings'):
            return self._profile_settings.copy()
        return {}

    def _create_provider_manager(self):
        """Create a provider manager using the loaded configuration."""
        from ..utils.config import load_config
        from .providers import ProviderManager, ProviderConfig, ProviderType, OpenRouterProvider, OllamaProvider, OpenAIProvider

        # Load the current configuration
        full_config = load_config()
        manager = ProviderManager()

        # Register providers based on the configuration
        for provider_config in full_config.get_enabled_providers():
            try:
                if provider_config.provider_type == "openrouter":
                    config = ProviderConfig(
                        provider_type=ProviderType.OPENROUTER,
                        api_key=provider_config.api_key,
                        base_url=provider_config.base_url,
                        default_model=provider_config.default_model,
                        additional_params=provider_config.additional_params
                    )
                    manager.register_provider("openrouter", OpenRouterProvider(config))

                elif provider_config.provider_type == "ollama":
                    config = ProviderConfig(
                        provider_type=ProviderType.OLLAMA,
                        base_url=provider_config.base_url,
                        default_model=provider_config.default_model,
                        additional_params=provider_config.additional_params
                    )
                    manager.register_provider("ollama", OllamaProvider(config))

                elif provider_config.provider_type == "openai":
                    config = ProviderConfig(
                        provider_type=ProviderType.OPENAI,
                        api_key=provider_config.api_key,
                        base_url=provider_config.base_url,
                        default_model=provider_config.default_model,
                        additional_params=provider_config.additional_params
                    )
                    manager.register_provider("openai", OpenAIProvider(config))

                self.observability.log_info(f"Registered provider: {provider_config.name}")

            except Exception as e:
                self.observability.log_warning(f"Failed to register provider {provider_config.name}: {e}")

        return manager

    def build_context(
        self,
        query: str,
        tenant_id: Optional[str] = None,
        session_id: Optional[str] = None,
        run_id: Optional[str] = None,
        additional_context: Optional[Dict[str, Any]] = None,
        generate_response: bool = False
    ) -> ContextPackage:
        """
        Build a comprehensive context package for an agent.

        Args:
            query: The user query or request
            tenant_id: Tenant identifier (uses default if not provided)
            session_id: Session identifier (creates new if not provided)
            run_id: Run identifier (creates new if not provided)
            additional_context: Additional context to include
            generate_response: If True, also generate LLM response using the built context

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
                    # Prepare profile context for retrieval
                    profile_context = None
                    if self.tuning_profile:
                        # Convert enum to string value if needed
                        strategy = self.tuning_profile.retrieval_strategy
                        if hasattr(strategy, 'value'):
                            strategy = strategy.value
                        elif hasattr(strategy, 'name'):
                            strategy = strategy.name.lower()

                        profile_context = {
                            'profile_name': self.tuning_profile.profile_name,
                            'max_results': self.tuning_profile.max_results,
                            'candidate_count': self.tuning_profile.candidate_count,
                            'similarity_threshold': self.tuning_profile.similarity_threshold,
                            'retrieval_strategy': strategy,
                            'enable_reranking': self.tuning_profile.enable_reranking,
                            'diversity_threshold': self.tuning_profile.diversity_threshold
                        }

                    retrieved_documents = self.retrieval_engine.retrieve(
                        query=query,
                        tenant_id=tenant_id,
                        max_results=self.config.max_retrieved_docs,
                        threshold=self.config.retrieval_threshold,
                        profile_context=profile_context
                    )

                # Get provider information - use the first available provider
                available_providers = list(self.provider_manager._providers.keys())
                primary_provider = available_providers[0] if available_providers else "unknown"
                provider_info = self.provider_manager.get_provider_info(primary_provider)

                # Calculate quality scores
                grounding_score = self._calculate_grounding_score(
                    query, retrieved_documents
                )
                relevance_score = self._calculate_relevance_score(
                    query, retrieved_documents, messages
                )
                confidence_score = self._calculate_confidence_score(
                    grounding_score, relevance_score
                )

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

                # Generate LLM response if requested
                llm_response = None
                response_metadata = {}
                final_prompt = None
                context_sections = []
                prompt_template_used = None

                if generate_response:
                    try:
                        llm_response, response_metadata, final_prompt, context_sections, prompt_template_used = self._generate_llm_response(
                            query, messages, retrieved_documents, primary_provider
                        )
                    except Exception as e:
                        self.observability.log_warning(f"Failed to generate LLM response: {e}")
                        response_metadata["error"] = str(e)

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
                    provider_info=provider_info,
                    llm_response=llm_response,
                    response_metadata=response_metadata,
                    final_prompt=final_prompt,
                    context_sections=context_sections,
                    prompt_template_used=prompt_template_used
                )

                # Record metrics
                self.observability.record_metric("context_packages_built", 1, {
                    "tenant_id": tenant_id,
                    "has_retrieval": len(retrieved_documents) > 0,
                    "has_response": llm_response is not None
                })

                trace.set_attribute("confidence_score", confidence_score)
                trace.set_attribute("token_count", token_count)
                trace.set_attribute("source_count", len(retrieved_documents))
                if llm_response:
                    trace.set_attribute("response_generated", True)
                    trace.set_attribute("response_length", len(llm_response))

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

        # Get profile settings if available
        profile_settings = getattr(self, '_profile_settings', {})
        max_results = getattr(self.tuning_profile, 'max_results', self.config.max_retrieved_docs) if self.tuning_profile else self.config.max_retrieved_docs

        # Simple scoring based on number and quality of retrieved documents
        base_score = min(len(retrieved_documents) / max_results, 1.0)

        # Weight by average relevance scores if available
        if retrieved_documents and "score" in retrieved_documents[0]:
            avg_relevance = sum(doc.get("score", 0.0) for doc in retrieved_documents) / len(retrieved_documents)
            score = base_score * avg_relevance
        else:
            score = base_score * 0.7  # Default moderate score

        # Apply profile-specific adjustments
        if self.tuning_profile:
            # Higher requirements for precision-critical profiles
            if self.tuning_profile.profile_name == "precision_critical":
                score = score * 0.9  # Be more conservative
            # Lower requirements for creative profiles
            elif self.tuning_profile.profile_name == "creative":
                score = min(score * 1.2, 1.0)  # Be more lenient

        return score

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

        # Get profile-specific max values
        max_results = getattr(self.tuning_profile, 'max_results', self.config.max_retrieved_docs) if self.tuning_profile else self.config.max_retrieved_docs

        # Normalize factors
        query_factor = min(query_words / 10, 1.0)  # Longer queries are better
        context_factor = min(context_messages / 10, 1.0)  # More context is better
        doc_factor = min(doc_count / max_results, 1.0)

        base_score = (query_factor + context_factor + doc_factor) / 3

        # Apply profile-specific adjustments
        if self.tuning_profile:
            # Conversational profiles value recent context more
            if self.tuning_profile.profile_name == "conversational":
                recent_messages = min(context_messages, 5)  # Last 5 messages
                recency_boost = min(recent_messages / 5, 1.0) * 0.2
                base_score = min(base_score + recency_boost, 1.0)

            # Knowledge-heavy profiles value document diversity
            elif self.tuning_profile.profile_name == "knowledge_heavy":
                if doc_count >= 5:  # Bonus for having many sources
                    diversity_boost = min((doc_count - 5) * 0.1, 0.3)
                    base_score = min(base_score + diversity_boost, 1.0)

        return base_score

    def _calculate_confidence_score(
        self,
        grounding_score: float,
        relevance_score: float
    ) -> float:
        """
        Calculate overall confidence score using profile-aware weighting.

        Args:
            grounding_score: Score for context grounding
            relevance_score: Score for context relevance

        Returns:
            Weighted confidence score
        """
        # Get profile-specific weights
        if hasattr(self, '_profile_settings') and self._profile_settings:
            grounding_weight = self._profile_settings.get('grounding_score_weight', 0.4)
            relevance_weight = self._profile_settings.get('relevance_score_weight', 0.4)
            confidence_weight = self._profile_settings.get('confidence_score_weight', 0.2)

            # Calculate base confidence from grounding and relevance
            base_confidence = (grounding_score * grounding_weight +
                             relevance_score * relevance_weight) / (grounding_weight + relevance_weight)

            # Apply final confidence weight (this acts as a confidence multiplier)
            confidence_score = base_confidence * (1.0 + confidence_weight)

            # Ensure we don't exceed 1.0
            confidence_score = min(confidence_score, 1.0)
        else:
            # Default calculation if no profile
            confidence_score = (grounding_score + relevance_score) / 2

        return confidence_score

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

    def _generate_llm_response(
        self,
        query: str,
        messages: List[Dict[str, Any]],
        retrieved_documents: List[Dict[str, Any]],
        provider_name: str
    ) -> tuple[str, Dict[str, Any], str, List[str], str]:
        """
        Generate LLM response using the assembled context.

        Args:
            query: User query
            messages: Conversation messages
            retrieved_documents: Retrieved context documents
            provider_name: Name of the provider to use

        Returns:
            Tuple of (response_text, metadata, final_prompt, context_sections, template_type)
        """
        import time
        start_time = time.time()

        # Get profile settings for generation parameters
        profile_settings = getattr(self, '_profile_settings', {})
        temperature = profile_settings.get('temperature', 0.7)
        top_p = profile_settings.get('top_p', 0.9)
        max_tokens = profile_settings.get('max_tokens', 1000)

        # Build the prompt and capture context information
        prompt, context_sections, prompt_template = self._build_prompt(query, messages, retrieved_documents, profile_settings)

        # Get LLM instance from provider
        provider = self.provider_manager._providers.get(provider_name)
        if not provider:
            raise ValueError(f"Provider {provider_name} not found")

        try:
            # Get LLM client with profile-specific parameters
            llm = provider.get_llm(
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens
            )

            # Generate response
            response = llm.invoke(prompt)

            # Extract response text
            if hasattr(response, 'content'):
                response_text = response.content
            elif isinstance(response, str):
                response_text = response
            else:
                response_text = str(response)

            # Calculate generation metadata
            generation_time = time.time() - start_time
            metadata = {
                'provider': provider_name,
                'temperature': temperature,
                'top_p': top_p,
                'max_tokens': max_tokens,
                'generation_time_ms': generation_time * 1000,
                'prompt_length': len(prompt),
                'response_length': len(response_text),
                'profile_name': getattr(self.tuning_profile, 'profile_name', 'none')
            }

            self.observability.log_info(f"Generated response using {provider_name} (temp={temperature})")

            return response_text, metadata, prompt, context_sections, prompt_template

        except Exception as e:
            self.observability.log_error(f"LLM generation failed: {e}")
            raise

    def _build_prompt(
        self,
        query: str,
        messages: List[Dict[str, Any]],
        retrieved_documents: List[Dict[str, Any]],
        profile_settings: Dict[str, Any]
    ) -> tuple[str, List[str], str]:
        """
        Build the prompt for LLM generation based on tuning profile.

        Args:
            query: User query
            messages: Conversation messages
            retrieved_documents: Retrieved context documents
            profile_settings: Profile-specific settings

        Returns:
            Tuple of (formatted_prompt, context_sections, template_type)
        """
        prompt_template = profile_settings.get('prompt_template', 'standard')
        require_citations = profile_settings.get('require_citations', False)

        # Build context from retrieved documents
        context_sections = []
        if retrieved_documents:
            context_sections.append("## Retrieved Context:")
            for i, doc in enumerate(retrieved_documents, 1):
                content = doc.get('content', '')
                source = doc.get('metadata', {}).get('source', f'Document {i}')
                if require_citations:
                    context_sections.append(f"[{i}] {source}: {content}")
                else:
                    context_sections.append(f"{content}")

        # Build conversation history
        if len(messages) > 1:  # More than just the current query
            context_sections.append("\\n## Conversation History:")
            for msg in messages[:-1]:  # Exclude current query
                role = msg.get('role', 'user')
                content = msg.get('content', '')
                context_sections.append(f"{role.title()}: {content}")

        # Build prompt based on template style
        if prompt_template == 'detailed':
            prompt = self._build_detailed_prompt(query, context_sections, require_citations, profile_settings)
        elif prompt_template == 'concise':
            prompt = self._build_concise_prompt(query, context_sections)
        elif prompt_template == 'creative':
            prompt = self._build_creative_prompt(query, context_sections)
        else:  # standard
            prompt = self._build_standard_prompt(query, context_sections, require_citations)

        return prompt, context_sections, prompt_template

    def _build_standard_prompt(self, query: str, context_sections: List[str], require_citations: bool) -> str:
        """Build standard prompt template."""
        context = "\\n".join(context_sections)
        citation_instruction = "\\nPlease cite your sources using [1], [2], etc." if require_citations else ""

        prompt = f"""You are a helpful AI assistant. Please answer the following question using the provided context.

{context}

## Question:
{query}

## Answer:
Please provide a comprehensive and accurate answer based on the context above.{citation_instruction}"""

        return prompt

    def _build_detailed_prompt(self, query: str, context_sections: List[str], require_citations: bool, profile_settings: Dict[str, Any]) -> str:
        """Build detailed prompt template for knowledge-heavy tasks."""
        context = "\\n".join(context_sections)
        grounding_min = profile_settings.get('grounding_minimum', 0.5)

        prompt = f"""You are an expert AI assistant specializing in comprehensive research and analysis. Your task is to provide thorough, well-researched answers with high attention to detail and accuracy.

{context}

## Analysis Guidelines:
- Ensure your response is well-grounded in the provided sources
- Maintain high accuracy (minimum grounding requirement: {grounding_min:.1%})
- Provide comprehensive coverage of the topic
- Include relevant details and nuances
{"- Cite all sources using [1], [2], etc. format" if require_citations else ""}

## Question:
{query}

## Comprehensive Analysis:"""

        return prompt

    def _build_concise_prompt(self, query: str, context_sections: List[str]) -> str:
        """Build concise prompt template for conversational tasks."""
        context = "\\n".join(context_sections)

        prompt = f"""You are a friendly and helpful AI assistant. Please provide a clear, concise answer to the user's question.

{context}

Question: {query}

Answer:"""

        return prompt

    def _build_creative_prompt(self, query: str, context_sections: List[str]) -> str:
        """Build creative prompt template for creative tasks."""
        context = "\\n".join(context_sections)

        prompt = f"""You are a creative AI assistant that excels at generating original, innovative ideas. Feel free to think outside the box and explore creative possibilities.

{context}

## Creative Challenge:
{query}

## Creative Response:
Let your imagination flow and provide innovative, original ideas:"""

        return prompt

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