"""
Enhanced Pydantic models with context metadata for structured output.

This module extends the original structured output models with additional
context management fields including retrieval metadata, quality scores,
and provider information.
"""

from pydantic import BaseModel, Field, field_validator
from typing import List, Optional, Dict, Any
from enum import Enum
from datetime import datetime, timezone

# Import base models (matching the original structure)
class TaskPriority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


class WeatherCondition(str, Enum):
    SUNNY = "sunny"
    CLOUDY = "cloudy"
    RAINY = "rainy"
    SNOWY = "snowy"
    STORMY = "stormy"


class Task(BaseModel):
    """Individual task item with enhanced context tracking."""
    title: str = Field(description="Title of the task")
    description: str = Field(description="Detailed description of the task")
    priority: TaskPriority = Field(description="Priority level of the task")
    estimated_hours: Optional[float] = Field(default=None, description="Estimated hours to complete")

    # Enhanced fields
    dependencies: List[str] = Field(default_factory=list, description="List of task dependencies")
    tags: List[str] = Field(default_factory=list, description="Task tags or categories")
    confidence_score: float = Field(default=0.8, ge=0.0, le=1.0, description="Confidence in time estimate")


# Original models (for backward compatibility)
class WeatherResponse(BaseModel):
    """Structured response for weather queries"""
    location: str = Field(description="The location for which weather is reported")
    condition: WeatherCondition = Field(description="Current weather condition")
    temperature: int = Field(description="Temperature in Fahrenheit")
    humidity: Optional[int] = Field(default=None, description="Humidity percentage")
    description: str = Field(description="Brief description of the weather")


class TaskAnalysisResponse(BaseModel):
    """Structured response for task analysis queries"""
    project_name: str = Field(description="Name of the project being analyzed")
    total_tasks: int = Field(description="Total number of tasks identified")
    tasks: List[Task] = Field(description="List of individual tasks")
    estimated_completion_time: str = Field(description="Estimated time to complete all tasks")
    recommendations: List[str] = Field(description="List of recommendations for project success")


class PersonResponse(BaseModel):
    """Structured response for person information queries"""
    name: str = Field(description="Full name of the person")
    age: Optional[int] = Field(default=None, description="Age in years")
    occupation: Optional[str] = Field(default=None, description="Primary occupation")
    location: Optional[str] = Field(default=None, description="Current location")
    notable_achievements: List[str] = Field(default_factory=list, description="List of notable achievements")


# Enhanced models with context metadata
class ContextMetadata(BaseModel):
    """Metadata about the context used to generate the response."""
    retrieved_documents_count: int = Field(default=0, description="Number of documents retrieved")
    grounding_score: float = Field(default=0.0, ge=0.0, le=1.0, description="How well grounded in sources")
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0, description="Relevance to query")
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0, description="Overall confidence")
    context_id: str = Field(description="Unique context identifier")
    provider: str = Field(default="unknown", description="LLM provider used")
    model: str = Field(default="unknown", description="Model used")
    processing_time_ms: Optional[float] = Field(default=None, description="Processing time in milliseconds")
    token_count: int = Field(default=0, description="Total tokens used")


class RetrievalSource(BaseModel):
    """Information about a source document used in the response."""
    source_id: str = Field(description="Source document identifier")
    title: Optional[str] = Field(default=None, description="Document title")
    excerpt: str = Field(description="Relevant excerpt from the document")
    relevance_score: float = Field(ge=0.0, le=100.0, description="Relevance score for this source (0-1 or 0-100)")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional source metadata")

    @field_validator('relevance_score')
    @classmethod
    def normalize_relevance_score(cls, v):
        """Normalize relevance_score to 0-1 range, handling both percentage and decimal formats."""
        if v is None:
            return 0.8
        # If value is > 1, assume it's a percentage (0-100) and convert to decimal (0-1)
        if v > 1.0:
            return min(v / 100.0, 1.0)
        # If value is already 0-1, keep as is
        return max(0.0, min(v, 1.0))


class EnhancedWeatherResponse(WeatherResponse):
    """Enhanced weather response with context metadata."""

    # Additional weather fields
    wind_speed: Optional[int] = Field(default=None, description="Wind speed in mph")
    visibility: Optional[str] = Field(default=None, description="Visibility conditions")
    uv_index: Optional[int] = Field(default=None, description="UV index")
    air_quality: Optional[str] = Field(default=None, description="Air quality assessment")

    # Context enhancement fields
    context_metadata: Optional[ContextMetadata] = Field(default=None, description="Context processing metadata")
    sources: List[RetrievalSource] = Field(default_factory=list, description="Sources used for weather data")
    local_insights: List[str] = Field(default_factory=list, description="Local weather insights from context")
    forecast_reliability: float = Field(default=0.8, ge=0.0, le=100.0, description="Reliability of forecast data (0-1 or 0-100)")

    # Temporal information
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc), description="Response generation time")
    data_freshness: Optional[str] = Field(default=None, description="How recent the weather data is")

    @field_validator('forecast_reliability')
    @classmethod
    def normalize_forecast_reliability(cls, v):
        """Normalize forecast_reliability to 0-1 range, handling both percentage and decimal formats."""
        if v is None:
            return 0.8
        # If value is > 1, assume it's a percentage (0-100) and convert to decimal (0-1)
        if v > 1.0:
            return min(v / 100.0, 1.0)
        # If value is already 0-1, keep as is
        return max(0.0, min(v, 1.0))


class EnhancedTask(Task):
    """Enhanced task with additional project context."""
    subtasks: List[str] = Field(default_factory=list, description="List of subtasks")
    resources_needed: List[str] = Field(default_factory=list, description="Required resources")
    risk_factors: List[str] = Field(default_factory=list, description="Potential risk factors")
    success_criteria: List[str] = Field(default_factory=list, description="Success criteria")
    similar_examples: List[str] = Field(default_factory=list, description="Similar examples from context")


class EnhancedTaskAnalysisResponse(TaskAnalysisResponse):
    """Enhanced task analysis response with context metadata."""

    # Enhanced task list
    tasks: List[EnhancedTask] = Field(description="List of enhanced individual tasks")

    # Additional project fields
    project_category: Optional[str] = Field(default=None, description="Project category or type")
    complexity_score: float = Field(default=0.5, ge=0.0, le=1.0, description="Project complexity assessment")
    risk_assessment: List[str] = Field(default_factory=list, description="Major project risks identified")
    success_factors: List[str] = Field(default_factory=list, description="Key success factors")

    # Context enhancement fields
    context_metadata: Optional[ContextMetadata] = Field(default=None, description="Context processing metadata")
    sources: List[RetrievalSource] = Field(default_factory=list, description="Sources used for analysis")
    similar_projects: List[str] = Field(default_factory=list, description="Similar projects from knowledge base")
    best_practices: List[str] = Field(default_factory=list, description="Relevant best practices")

    # Quality metrics
    estimate_confidence: float = Field(default=0.7, ge=0.0, le=1.0, description="Confidence in time estimates")
    completeness_score: float = Field(default=0.8, ge=0.0, le=1.0, description="How complete the analysis is")


class EnhancedPersonResponse(PersonResponse):
    """Enhanced person response with context metadata."""

    # Additional biographical fields
    birth_date: Optional[str] = Field(default=None, description="Date of birth")
    education: List[str] = Field(default_factory=list, description="Educational background")
    career_highlights: List[str] = Field(default_factory=list, description="Major career milestones")
    organizations: List[str] = Field(default_factory=list, description="Associated organizations")
    awards: List[str] = Field(default_factory=list, description="Awards and honors received")

    # Context enhancement fields
    context_metadata: Optional[ContextMetadata] = Field(default=None, description="Context processing metadata")
    sources: List[RetrievalSource] = Field(default_factory=list, description="Sources used for information")
    related_people: List[str] = Field(default_factory=list, description="Related people from knowledge base")
    recent_news: List[str] = Field(default_factory=list, description="Recent news or updates")

    # Verification fields
    information_freshness: Optional[str] = Field(default=None, description="How recent the information is")
    verification_level: str = Field(default="unverified", description="Level of information verification")
    conflicting_sources: List[str] = Field(default_factory=list, description="Any conflicting information found")


# Utility models for context management
class QueryAnalysis(BaseModel):
    """Analysis of the input query for better routing and processing."""
    query_type: str = Field(description="Type of query (weather, task, person, etc.)")
    intent: str = Field(description="Primary intent of the query")
    entities: List[str] = Field(default_factory=list, description="Named entities extracted")
    keywords: List[str] = Field(default_factory=list, description="Key terms identified")
    complexity_score: float = Field(ge=0.0, le=1.0, description="Query complexity assessment")
    ambiguity_score: float = Field(ge=0.0, le=1.0, description="Query ambiguity level")


class ResponseQuality(BaseModel):
    """Quality assessment of the generated response."""
    completeness: float = Field(ge=0.0, le=1.0, description="How complete the response is")
    accuracy: float = Field(ge=0.0, le=1.0, description="Estimated accuracy of information")
    relevance: float = Field(ge=0.0, le=1.0, description="Relevance to the query")
    coherence: float = Field(ge=0.0, le=1.0, description="Internal coherence of response")
    source_quality: float = Field(ge=0.0, le=1.0, description="Quality of source materials")

    @property
    def overall_score(self) -> float:
        """Calculate overall quality score."""
        return (self.completeness + self.accuracy + self.relevance +
                self.coherence + self.source_quality) / 5


class ConversationContext(BaseModel):
    """Context information about the ongoing conversation."""
    session_id: str = Field(description="Conversation session identifier")
    turn_number: int = Field(description="Current turn number in conversation")
    previous_topics: List[str] = Field(default_factory=list, description="Topics discussed previously")
    user_preferences: Dict[str, Any] = Field(default_factory=dict, description="Inferred user preferences")
    conversation_flow: List[str] = Field(default_factory=list, description="Flow of conversation topics")


# Factory functions for creating enhanced responses
def create_enhanced_weather_response(
    basic_response: WeatherResponse,
    context_metadata: Optional[ContextMetadata] = None,
    sources: Optional[List[RetrievalSource]] = None
) -> EnhancedWeatherResponse:
    """Create an enhanced weather response from a basic one."""
    return EnhancedWeatherResponse(
        **basic_response.dict(),
        context_metadata=context_metadata,
        sources=sources or []
    )


def create_enhanced_task_response(
    basic_response: TaskAnalysisResponse,
    context_metadata: Optional[ContextMetadata] = None,
    sources: Optional[List[RetrievalSource]] = None
) -> EnhancedTaskAnalysisResponse:
    """Create an enhanced task analysis response from a basic one."""
    # Convert basic tasks to enhanced tasks
    enhanced_tasks = [
        EnhancedTask(**task.dict()) for task in basic_response.tasks
    ]

    return EnhancedTaskAnalysisResponse(
        project_name=basic_response.project_name,
        total_tasks=basic_response.total_tasks,
        tasks=enhanced_tasks,
        estimated_completion_time=basic_response.estimated_completion_time,
        recommendations=basic_response.recommendations,
        context_metadata=context_metadata,
        sources=sources or []
    )


def create_enhanced_person_response(
    basic_response: PersonResponse,
    context_metadata: Optional[ContextMetadata] = None,
    sources: Optional[List[RetrievalSource]] = None
) -> EnhancedPersonResponse:
    """Create an enhanced person response from a basic one."""
    return EnhancedPersonResponse(
        **basic_response.dict(),
        context_metadata=context_metadata,
        sources=sources or []
    )


# Validation utilities
def validate_response_quality(response: BaseModel) -> ResponseQuality:
    """Validate and score the quality of a response."""
    # This is a placeholder implementation
    # In a real system, this would use more sophisticated analysis

    completeness = 0.8  # Based on required fields being filled
    accuracy = 0.9      # Based on source quality
    relevance = 0.85    # Based on context matching
    coherence = 0.9     # Based on internal consistency
    source_quality = 0.7  # Based on source metadata

    return ResponseQuality(
        completeness=completeness,
        accuracy=accuracy,
        relevance=relevance,
        coherence=coherence,
        source_quality=source_quality
    )