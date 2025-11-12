"""
Shared Pydantic models for the context manager.

Provides common data structures and validation models
used across the context manager components.
"""

from typing import Dict, List, Any, Optional, Union
from datetime import datetime, timezone
from pydantic import BaseModel, Field, validator
from enum import Enum


class ContextType(str, Enum):
    """Types of context information."""
    CONVERSATION = "conversation"
    DOCUMENT = "document"
    SYSTEM = "system"
    RETRIEVAL = "retrieval"
    METADATA = "metadata"


class QualityLevel(str, Enum):
    """Quality levels for context scoring."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    EXCELLENT = "excellent"


class BaseContextModel(BaseModel):
    """
    Base model for all context-related data structures.

    Provides common fields and validation for context objects.
    """
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: Optional[datetime] = None
    tenant_id: str = Field(default="default", description="Tenant identifier for multi-tenancy")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")

    class Config:
        arbitrary_types_allowed = True
        use_enum_values = True

    def update_timestamp(self):
        """Update the updated_at timestamp."""
        self.updated_at = datetime.now(timezone.utc)


class ContextMetadata(BaseContextModel):
    """
    Metadata for context objects.

    Provides structured metadata with validation and typing.
    """
    context_type: ContextType
    source: str = Field(description="Source of the context")
    quality_level: QualityLevel = Field(default=QualityLevel.MEDIUM)
    confidence_score: float = Field(default=0.5, ge=0.0, le=1.0)
    relevance_score: float = Field(default=0.5, ge=0.0, le=1.0)
    tags: List[str] = Field(default_factory=list)
    version: str = Field(default="1.0")

    @validator('confidence_score', 'relevance_score')
    def validate_scores(cls, v):
        """Validate score values are in valid range."""
        if not 0.0 <= v <= 1.0:
            raise ValueError('Score must be between 0.0 and 1.0')
        return v


class DocumentMetadata(BaseContextModel):
    """
    Metadata for documents in the retrieval system.
    """
    document_id: str
    title: Optional[str] = None
    author: Optional[str] = None
    source_url: Optional[str] = None
    document_type: str = Field(default="text")
    language: str = Field(default="en")
    word_count: int = Field(default=0, ge=0)
    chunk_count: int = Field(default=0, ge=0)
    indexed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    tags: List[str] = Field(default_factory=list)
    summary: Optional[str] = None

    @validator('word_count', 'chunk_count')
    def validate_counts(cls, v):
        """Validate counts are non-negative."""
        if v < 0:
            raise ValueError('Count must be non-negative')
        return v


class ConversationMetadata(BaseContextModel):
    """
    Metadata for conversation sessions.
    """
    session_id: str
    participant_count: int = Field(default=2, ge=1)
    message_count: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    average_response_time: float = Field(default=0.0, ge=0.0)
    topics: List[str] = Field(default_factory=list)
    sentiment: Optional[str] = None
    quality_score: float = Field(default=0.5, ge=0.0, le=1.0)

    @validator('message_count', 'total_tokens')
    def validate_counts(cls, v):
        """Validate counts are non-negative."""
        if v < 0:
            raise ValueError('Count must be non-negative')
        return v


class RetrievalMetadata(BaseContextModel):
    """
    Metadata for retrieval operations.
    """
    query: str
    strategy: str = Field(description="Retrieval strategy used")
    results_count: int = Field(ge=0)
    execution_time_ms: float = Field(ge=0.0)
    average_score: float = Field(default=0.0, ge=0.0, le=1.0)
    max_score: float = Field(default=0.0, ge=0.0, le=1.0)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)
    filters_applied: Dict[str, Any] = Field(default_factory=dict)


class ProviderMetadata(BaseContextModel):
    """
    Metadata for LLM provider operations.
    """
    provider_name: str
    model_name: str
    request_tokens: int = Field(default=0, ge=0)
    response_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    response_time_ms: float = Field(ge=0.0)
    cost_estimate: float = Field(default=0.0, ge=0.0)
    success: bool = Field(default=True)
    error_message: Optional[str] = None

    @validator('total_tokens', always=True)
    def calculate_total_tokens(cls, v, values):
        """Calculate total tokens from request and response."""
        return values.get('request_tokens', 0) + values.get('response_tokens', 0)


class QualityMetrics(BaseModel):
    """
    Quality metrics for context evaluation.
    """
    grounding_score: float = Field(ge=0.0, le=1.0, description="How well grounded in sources")
    relevance_score: float = Field(ge=0.0, le=1.0, description="Relevance to query")
    coherence_score: float = Field(ge=0.0, le=1.0, description="Internal coherence")
    completeness_score: float = Field(ge=0.0, le=1.0, description="Completeness of information")
    confidence_score: float = Field(ge=0.0, le=1.0, description="Overall confidence")

    @property
    def overall_score(self) -> float:
        """Calculate overall quality score."""
        scores = [
            self.grounding_score,
            self.relevance_score,
            self.coherence_score,
            self.completeness_score,
            self.confidence_score
        ]
        return sum(scores) / len(scores)

    @property
    def quality_level(self) -> QualityLevel:
        """Determine quality level based on overall score."""
        score = self.overall_score
        if score >= 0.9:
            return QualityLevel.EXCELLENT
        elif score >= 0.7:
            return QualityLevel.HIGH
        elif score >= 0.5:
            return QualityLevel.MEDIUM
        else:
            return QualityLevel.LOW


class ContextSummary(BaseModel):
    """
    Summary of context information for reporting and monitoring.
    """
    session_id: str
    tenant_id: str
    time_range_start: datetime
    time_range_end: datetime

    # Conversation metrics
    total_messages: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    average_response_time: float = Field(ge=0.0)

    # Retrieval metrics
    total_queries: int = Field(ge=0)
    total_retrieved_docs: int = Field(ge=0)
    average_retrieval_score: float = Field(ge=0.0, le=1.0)

    # Quality metrics
    quality_metrics: QualityMetrics

    # Provider metrics
    provider_usage: Dict[str, int] = Field(default_factory=dict)
    total_cost_estimate: float = Field(default=0.0, ge=0.0)

    # System metrics
    error_count: int = Field(default=0, ge=0)
    success_rate: float = Field(ge=0.0, le=1.0)

    @validator('success_rate', always=True)
    def calculate_success_rate(cls, v, values):
        """Calculate success rate from errors and total operations."""
        total_ops = values.get('total_queries', 0) + values.get('total_messages', 0)
        errors = values.get('error_count', 0)
        if total_ops == 0:
            return 1.0
        return max(0.0, (total_ops - errors) / total_ops)


class SystemHealth(BaseModel):
    """
    System health status for monitoring.
    """
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    overall_status: str = Field(description="Overall system status")

    # Component health
    context_manager: bool = Field(default=True)
    providers: Dict[str, bool] = Field(default_factory=dict)
    retrieval_system: bool = Field(default=True)
    history_manager: bool = Field(default=True)
    observability: bool = Field(default=True)

    # Performance metrics
    average_response_time: float = Field(ge=0.0)
    memory_usage_mb: float = Field(ge=0.0)
    active_sessions: int = Field(ge=0)

    # Error tracking
    error_rate: float = Field(ge=0.0, le=1.0)
    last_error: Optional[str] = None
    last_error_time: Optional[datetime] = None

    @property
    def is_healthy(self) -> bool:
        """Determine if system is healthy."""
        return (
            self.context_manager and
            self.retrieval_system and
            self.history_manager and
            self.observability and
            self.error_rate < 0.1 and  # Less than 10% error rate
            any(self.providers.values())  # At least one provider healthy
        )


class ConfigValidationResult(BaseModel):
    """
    Result of configuration validation.
    """
    is_valid: bool
    issues: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)

    def add_issue(self, message: str):
        """Add a validation issue."""
        self.issues.append(message)
        self.is_valid = False

    def add_warning(self, message: str):
        """Add a validation warning."""
        self.warnings.append(message)

    def add_recommendation(self, message: str):
        """Add a recommendation."""
        self.recommendations.append(message)


# Utility functions for working with models

def create_document_metadata(
    document_id: str,
    title: Optional[str] = None,
    **kwargs
) -> DocumentMetadata:
    """Create document metadata with defaults."""
    return DocumentMetadata(
        document_id=document_id,
        title=title or f"Document {document_id[:8]}",
        **kwargs
    )


def create_conversation_metadata(
    session_id: str,
    **kwargs
) -> ConversationMetadata:
    """Create conversation metadata with defaults."""
    return ConversationMetadata(
        session_id=session_id,
        **kwargs
    )


def calculate_quality_level(scores: Dict[str, float]) -> QualityLevel:
    """Calculate quality level from a dictionary of scores."""
    if not scores:
        return QualityLevel.LOW

    average_score = sum(scores.values()) / len(scores)

    if average_score >= 0.9:
        return QualityLevel.EXCELLENT
    elif average_score >= 0.7:
        return QualityLevel.HIGH
    elif average_score >= 0.5:
        return QualityLevel.MEDIUM
    else:
        return QualityLevel.LOW