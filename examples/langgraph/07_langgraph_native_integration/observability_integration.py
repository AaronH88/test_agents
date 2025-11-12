"""
Unified observability integration for LangGraph-native context management.

This module creates a unified observability system that merges custom tracing,
metrics, and monitoring with LangGraph's native observability features including
LangSmith and OpenTelemetry integration.
"""

import os
import json
import time
import uuid
import functools
from typing import Dict, Any, List, Optional, Union, Callable, ContextManager
from datetime import datetime, timezone, timedelta
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from enum import Enum

from enhanced_state import NativeContextState

# OpenTelemetry imports
try:
    from opentelemetry import trace, metrics
    from opentelemetry.trace import Status, StatusCode, Span
    from opentelemetry.metrics import Meter
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader, ConsoleMetricExporter
    from opentelemetry.exporter.jaeger.thrift import JaegerExporter
    from opentelemetry.instrumentation.auto_instrumentation import sitecustomize
    OTEL_AVAILABLE = True
except ImportError:
    OTEL_AVAILABLE = False
    trace = None
    metrics = None
    Span = object


class ObservabilityLevel(str, Enum):
    """Levels of observability detail."""
    MINIMAL = "minimal"
    STANDARD = "standard"
    DETAILED = "detailed"
    DEBUG = "debug"


class MetricType(str, Enum):
    """Types of metrics to track."""
    COUNTER = "counter"
    HISTOGRAM = "histogram"
    GAUGE = "gauge"
    TIMER = "timer"


@dataclass
class TraceMetadata:
    """Metadata for trace spans."""
    operation_name: str
    tenant_id: str
    session_id: str
    run_id: str
    node_name: Optional[str] = None
    provider_name: Optional[str] = None
    custom_attributes: Optional[Dict[str, Any]] = None

    def to_attributes(self) -> Dict[str, Any]:
        """Convert to OpenTelemetry attributes."""
        attributes = {
            "operation.name": self.operation_name,
            "tenant.id": self.tenant_id,
            "session.id": self.session_id,
            "run.id": self.run_id
        }

        if self.node_name:
            attributes["node.name"] = self.node_name
        if self.provider_name:
            attributes["provider.name"] = self.provider_name
        if self.custom_attributes:
            for key, value in self.custom_attributes.items():
                attributes[f"custom.{key}"] = str(value)

        return attributes


@dataclass
class MetricData:
    """Data for a recorded metric."""
    metric_name: str
    metric_type: MetricType
    value: Union[int, float]
    timestamp: datetime
    labels: Dict[str, str]
    unit: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            **asdict(self),
            "timestamp": self.timestamp.isoformat()
        }


class UnifiedObservabilityManager:
    """
    Unified observability manager that integrates multiple observability systems.

    Combines:
    - Custom local tracing and metrics
    - OpenTelemetry for standardized observability
    - LangSmith integration (via environment variables)
    - Health monitoring and alerting
    """

    def __init__(
        self,
        level: ObservabilityLevel = ObservabilityLevel.STANDARD,
        enable_local_tracing: bool = True,
        enable_otel: bool = True,
        enable_langsmith: bool = None,
        service_name: str = "langgraph-context-manager"
    ):
        """
        Initialize unified observability manager.

        Args:
            level: Observability detail level
            enable_local_tracing: Enable local tracing system
            enable_otel: Enable OpenTelemetry
            enable_langsmith: Enable LangSmith (auto-detect if None)
            service_name: Service name for tracing
        """
        self.level = level
        self.service_name = service_name
        self.enable_local_tracing = enable_local_tracing
        self.enable_otel = enable_otel and OTEL_AVAILABLE

        # Auto-detect LangSmith
        if enable_langsmith is None:
            self.enable_langsmith = bool(os.getenv("LANGSMITH_API_KEY"))
        else:
            self.enable_langsmith = enable_langsmith

        # Initialize systems
        self._init_local_tracing()
        self._init_opentelemetry()
        self._init_metrics_storage()

        # State tracking
        self.active_spans = {}
        self.metrics_buffer = []
        self.health_status = {"status": "healthy", "checks": {}}

    def _init_local_tracing(self):
        """Initialize local tracing system."""
        self.local_traces = {}
        self.trace_hierarchy = {}

    def _init_opentelemetry(self):
        """Initialize OpenTelemetry tracing and metrics."""
        if not self.enable_otel:
            self.otel_tracer = None
            self.otel_meter = None
            return

        try:
            # Setup tracer
            tracer_provider = TracerProvider()
            trace.set_tracer_provider(tracer_provider)

            # Add exporters based on configuration
            if os.getenv("JAEGER_ENDPOINT"):
                jaeger_exporter = JaegerExporter(
                    agent_host_name=os.getenv("JAEGER_HOST", "localhost"),
                    agent_port=int(os.getenv("JAEGER_PORT", "14268"))
                )
                tracer_provider.add_span_processor(
                    BatchSpanProcessor(jaeger_exporter)
                )
            else:
                # Fallback to console exporter for development
                tracer_provider.add_span_processor(
                    BatchSpanProcessor(ConsoleSpanExporter())
                )

            self.otel_tracer = trace.get_tracer(self.service_name)

            # Setup metrics
            metric_reader = PeriodicExportingMetricReader(
                ConsoleMetricExporter(), export_interval_millis=10000
            )
            meter_provider = MeterProvider(metric_readers=[metric_reader])
            metrics.set_meter_provider(meter_provider)
            self.otel_meter = metrics.get_meter(self.service_name)

            # Create standard metrics
            self._init_standard_metrics()

        except Exception as e:
            print(f"Failed to initialize OpenTelemetry: {e}")
            self.otel_tracer = None
            self.otel_meter = None

    def _init_standard_metrics(self):
        """Initialize standard OpenTelemetry metrics."""
        if not self.otel_meter:
            return

        # Counters
        self.node_execution_counter = self.otel_meter.create_counter(
            "langgraph_node_executions_total",
            description="Total number of node executions"
        )

        self.retrieval_requests_counter = self.otel_meter.create_counter(
            "retrieval_requests_total",
            description="Total number of retrieval requests"
        )

        self.provider_requests_counter = self.otel_meter.create_counter(
            "provider_requests_total",
            description="Total number of provider requests"
        )

        # Histograms
        self.node_duration_histogram = self.otel_meter.create_histogram(
            "langgraph_node_duration_ms",
            description="Node execution duration in milliseconds"
        )

        self.retrieval_duration_histogram = self.otel_meter.create_histogram(
            "retrieval_duration_ms",
            description="Retrieval duration in milliseconds"
        )

        # Gauges
        self.active_sessions_gauge = self.otel_meter.create_up_down_counter(
            "active_sessions",
            description="Number of active sessions"
        )

        self.confidence_score_gauge = self.otel_meter.create_histogram(
            "confidence_score",
            description="Quality confidence scores"
        )

    def _init_metrics_storage(self):
        """Initialize metrics storage."""
        self.metrics_store = {
            "counters": {},
            "histograms": {},
            "gauges": {},
            "timers": {}
        }

    @contextmanager
    def trace_context(
        self,
        operation_name: str,
        metadata: TraceMetadata,
        tags: Optional[Dict[str, Any]] = None
    ):
        """
        Create a unified trace context that works with multiple systems.

        Args:
            operation_name: Name of the operation being traced
            metadata: Trace metadata
            tags: Additional tags for the trace

        Yields:
            Trace context that can be used to add attributes and record metrics
        """
        span_id = str(uuid.uuid4())
        start_time = time.time()

        # Local tracing
        local_span = None
        if self.enable_local_tracing:
            local_span = self._start_local_span(span_id, operation_name, metadata, tags)

        # OpenTelemetry tracing
        otel_span = None
        if self.otel_tracer:
            otel_span = self.otel_tracer.start_span(operation_name)
            # Set attributes from metadata
            for key, value in metadata.to_attributes().items():
                otel_span.set_attribute(key, value)
            if tags:
                for key, value in tags.items():
                    otel_span.set_attribute(f"tag.{key}", str(value))

        # LangSmith tracing (automatic via environment variables)
        # No additional code needed - LangGraph handles this automatically

        # Create unified context
        context = UnifiedTraceContext(
            span_id=span_id,
            operation_name=operation_name,
            metadata=metadata,
            local_span=local_span,
            otel_span=otel_span,
            observability_manager=self
        )

        try:
            yield context

            # Record success
            if otel_span:
                otel_span.set_status(Status(StatusCode.OK))

        except Exception as e:
            # Record error
            error_msg = str(e)
            if local_span:
                local_span["error"] = error_msg
                local_span["status"] = "error"

            if otel_span:
                otel_span.set_status(Status(StatusCode.ERROR, error_msg))
                otel_span.record_exception(e)

            raise

        finally:
            # Finalize spans
            duration_ms = (time.time() - start_time) * 1000

            if local_span:
                local_span["duration_ms"] = duration_ms
                local_span["end_time"] = datetime.now(timezone.utc).isoformat()

            if otel_span:
                otel_span.set_attribute("duration_ms", duration_ms)
                otel_span.end()

            # Record metrics
            self._record_operation_metrics(operation_name, duration_ms, metadata, tags)

    def _start_local_span(
        self,
        span_id: str,
        operation_name: str,
        metadata: TraceMetadata,
        tags: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Start a local trace span."""
        span = {
            "span_id": span_id,
            "operation_name": operation_name,
            "start_time": datetime.now(timezone.utc).isoformat(),
            "metadata": asdict(metadata),
            "tags": tags or {},
            "attributes": {},
            "events": [],
            "status": "active"
        }

        self.local_traces[span_id] = span
        return span

    def _record_operation_metrics(
        self,
        operation_name: str,
        duration_ms: float,
        metadata: TraceMetadata,
        tags: Optional[Dict[str, Any]]
    ):
        """Record metrics for an operation."""
        labels = {
            "operation": operation_name,
            "tenant_id": metadata.tenant_id
        }

        if metadata.node_name:
            labels["node_name"] = metadata.node_name
        if metadata.provider_name:
            labels["provider_name"] = metadata.provider_name

        # OpenTelemetry metrics
        if self.otel_meter:
            if operation_name.startswith("node_"):
                self.node_execution_counter.add(1, labels)
                self.node_duration_histogram.record(duration_ms, labels)
            elif operation_name.startswith("retrieval_"):
                self.retrieval_requests_counter.add(1, labels)
                self.retrieval_duration_histogram.record(duration_ms, labels)
            elif operation_name.startswith("provider_"):
                self.provider_requests_counter.add(1, labels)

        # Local metrics
        self.record_metric(
            f"{operation_name}_duration",
            duration_ms,
            MetricType.HISTOGRAM,
            labels
        )

        self.record_metric(
            f"{operation_name}_count",
            1,
            MetricType.COUNTER,
            labels
        )

    def record_metric(
        self,
        metric_name: str,
        value: Union[int, float],
        metric_type: MetricType,
        labels: Optional[Dict[str, str]] = None,
        unit: Optional[str] = None
    ):
        """
        Record a custom metric.

        Args:
            metric_name: Name of the metric
            value: Metric value
            metric_type: Type of metric
            labels: Metric labels
            unit: Unit of measurement
        """
        metric_data = MetricData(
            metric_name=metric_name,
            metric_type=metric_type,
            value=value,
            timestamp=datetime.now(timezone.utc),
            labels=labels or {},
            unit=unit
        )

        # Store in local metrics
        metric_store = self.metrics_store[metric_type.value + "s"]
        if metric_name not in metric_store:
            metric_store[metric_name] = []

        metric_store[metric_name].append(metric_data)

        # Limit storage size
        if len(metric_store[metric_name]) > 1000:
            metric_store[metric_name] = metric_store[metric_name][-500:]

    def get_metrics_summary(self, time_window_minutes: int = 60) -> Dict[str, Any]:
        """
        Get summary of metrics within a time window.

        Args:
            time_window_minutes: Time window in minutes

        Returns:
            Metrics summary
        """
        cutoff_time = datetime.now(timezone.utc) - timedelta(minutes=time_window_minutes)
        summary = {}

        for metric_type, metrics in self.metrics_store.items():
            summary[metric_type] = {}

            for metric_name, metric_list in metrics.items():
                # Filter by time window
                recent_metrics = [
                    m for m in metric_list
                    if m.timestamp > cutoff_time
                ]

                if recent_metrics:
                    values = [m.value for m in recent_metrics]
                    summary[metric_type][metric_name] = {
                        "count": len(values),
                        "sum": sum(values),
                        "avg": sum(values) / len(values),
                        "min": min(values),
                        "max": max(values),
                        "latest": values[-1]
                    }

        return summary

    def get_health_status(self) -> Dict[str, Any]:
        """
        Get overall system health status.

        Returns:
            Health status with checks
        """
        health_checks = {}

        # Check OpenTelemetry
        health_checks["opentelemetry"] = {
            "status": "healthy" if self.otel_tracer else "disabled",
            "enabled": self.enable_otel
        }

        # Check LangSmith
        health_checks["langsmith"] = {
            "status": "healthy" if self.enable_langsmith else "disabled",
            "enabled": self.enable_langsmith
        }

        # Check local tracing
        health_checks["local_tracing"] = {
            "status": "healthy" if self.enable_local_tracing else "disabled",
            "trace_count": len(self.local_traces)
        }

        # Check metrics storage
        total_metrics = sum(
            len(metrics) for metrics in self.metrics_store.values()
            for metrics in metrics.values()
        )
        health_checks["metrics"] = {
            "status": "healthy",
            "total_metrics": total_metrics
        }

        # Overall status
        overall_status = "healthy"
        if not any(check["status"] == "healthy" for check in health_checks.values()):
            overall_status = "unhealthy"

        return {
            "status": overall_status,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "checks": health_checks
        }

    def create_node_decorator(self, node_name: str):
        """
        Create a decorator for LangGraph nodes that adds automatic observability.

        Args:
            node_name: Name of the node

        Returns:
            Decorator function
        """
        def decorator(node_func: Callable):
            @functools.wraps(node_func)
            def wrapped_node(state: NativeContextState) -> Dict[str, Any]:
                # Extract metadata from state
                metadata = TraceMetadata(
                    operation_name=f"node_{node_name}",
                    tenant_id=state.get("tenant_id", "unknown"),
                    session_id=state.get("session_id", "unknown"),
                    run_id=state.get("run_id", "unknown"),
                    node_name=node_name,
                    provider_name=state.get("provider_name")
                )

                # Add state-specific tags
                tags = {
                    "message_count": len(state.get("messages", [])),
                    "retrieval_enabled": state.get("retrieval_enabled", False),
                    "has_retrieved_docs": len(state.get("retrieved_documents", [])) > 0
                }

                with self.trace_context(f"node_{node_name}", metadata, tags) as ctx:
                    # Execute node
                    result = node_func(state)

                    # Add result attributes to trace
                    if isinstance(result, dict):
                        ctx.add_attribute("result_keys", list(result.keys()))
                        if "quality_scores" in result:
                            scores = result["quality_scores"]
                            ctx.add_attribute("confidence_score", scores.get("confidence_score", 0.0))
                            ctx.add_attribute("grounding_score", scores.get("grounding_score", 0.0))

                        # Record quality metrics
                        if "quality_scores" in result:
                            scores = result["quality_scores"]
                            if "confidence_score" in scores:
                                self.record_metric(
                                    "confidence_score",
                                    scores["confidence_score"],
                                    MetricType.GAUGE,
                                    {"node_name": node_name, "tenant_id": metadata.tenant_id}
                                )

                    return result

            return wrapped_node
        return decorator


class UnifiedTraceContext:
    """
    Unified trace context that provides a consistent interface across different tracing systems.
    """

    def __init__(
        self,
        span_id: str,
        operation_name: str,
        metadata: TraceMetadata,
        local_span: Optional[Dict[str, Any]],
        otel_span: Optional[Span],
        observability_manager: UnifiedObservabilityManager
    ):
        self.span_id = span_id
        self.operation_name = operation_name
        self.metadata = metadata
        self.local_span = local_span
        self.otel_span = otel_span
        self.observability_manager = observability_manager

    def add_attribute(self, key: str, value: Any):
        """Add an attribute to the trace."""
        if self.local_span:
            self.local_span["attributes"][key] = value

        if self.otel_span:
            self.otel_span.set_attribute(key, str(value))

    def add_event(self, name: str, attributes: Optional[Dict[str, Any]] = None):
        """Add an event to the trace."""
        event_data = {
            "name": name,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "attributes": attributes or {}
        }

        if self.local_span:
            self.local_span["events"].append(event_data)

        if self.otel_span:
            self.otel_span.add_event(name, attributes or {})

    def record_exception(self, exception: Exception):
        """Record an exception in the trace."""
        if self.local_span:
            self.local_span["error"] = str(exception)
            self.local_span["exception_type"] = type(exception).__name__

        if self.otel_span:
            self.otel_span.record_exception(exception)


def create_observability_enhanced_graph(
    workflow,
    observability_manager: UnifiedObservabilityManager,
    auto_instrument_nodes: bool = True
):
    """
    Enhance a LangGraph workflow with unified observability.

    Args:
        workflow: LangGraph StateGraph workflow
        observability_manager: Observability manager instance
        auto_instrument_nodes: Whether to automatically instrument all nodes

    Returns:
        Enhanced workflow with observability
    """
    if auto_instrument_nodes:
        # This would require introspection of the graph
        # For now, we'll provide a helper for manual instrumentation
        pass

    # Add observability metadata to workflow
    workflow._observability_manager = observability_manager

    return workflow


# Example usage and testing
if __name__ == "__main__":
    from enhanced_state import StateBuilder
    from datetime import timedelta

    # Create observability manager
    obs_manager = UnifiedObservabilityManager(
        level=ObservabilityLevel.DETAILED,
        enable_local_tracing=True,
        enable_otel=True,
        service_name="langgraph-context-test"
    )

    print("Testing unified observability...")

    # Test trace context
    metadata = TraceMetadata(
        operation_name="test_operation",
        tenant_id="test-tenant",
        session_id="test-session",
        run_id="test-run",
        node_name="test_node"
    )

    with obs_manager.trace_context("test_operation", metadata) as ctx:
        ctx.add_attribute("test_attribute", "test_value")
        ctx.add_event("test_event", {"key": "value"})

        # Simulate some work
        time.sleep(0.1)

    print("Trace context test completed")

    # Test metrics
    obs_manager.record_metric(
        "test_metric",
        42.0,
        MetricType.GAUGE,
        {"test_label": "test_value"}
    )

    # Test node decorator
    @obs_manager.create_node_decorator("example_node")
    def example_node(state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "quality_scores": {
                "confidence_score": 0.85,
                "grounding_score": 0.90
            }
        }

    # Test the decorated node
    builder = StateBuilder(tenant_id="test-tenant")
    test_state = builder.create_initial_state("Test message")

    result = example_node(test_state)
    print(f"Node execution result: {result}")

    # Get metrics summary
    summary = obs_manager.get_metrics_summary()
    print(f"Metrics summary: {len(summary)} metric types")

    # Get health status
    health = obs_manager.get_health_status()
    print(f"Health status: {health['status']}")

    print("Unified observability tests completed!")