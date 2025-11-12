"""
Observability system for the context manager.

Provides structured logging, metrics collection, and distributed tracing
with OpenTelemetry integration for enterprise monitoring.
"""

import logging
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict, deque


class LogLevel(str, Enum):
    """Log levels."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


@dataclass
class TracingConfig:
    """Configuration for distributed tracing."""
    service_name: str = "context-manager"
    service_version: str = "0.1.0"
    environment: str = "development"
    enable_console_exporter: bool = True
    enable_otlp_exporter: bool = False
    otlp_endpoint: Optional[str] = None


@dataclass
class MetricPoint:
    """A single metric measurement."""
    name: str
    value: float
    timestamp: datetime
    tags: Dict[str, str] = field(default_factory=dict)
    metric_type: str = "counter"  # counter, gauge, histogram


@dataclass
class TraceSpan:
    """A trace span for manual tracing."""
    span_id: str
    parent_id: Optional[str]
    operation_name: str
    start_time: datetime
    end_time: Optional[datetime] = None
    attributes: Dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    status_message: str = ""


class SimpleTracer:
    """Simple tracer implementation when OpenTelemetry is not available."""

    def __init__(self):
        self.spans: Dict[str, TraceSpan] = {}
        self.active_spans: List[str] = []

    def start_span(self, operation_name: str, attributes: Dict[str, Any] = None) -> str:
        """Start a new span."""
        span_id = str(uuid.uuid4())
        parent_id = self.active_spans[-1] if self.active_spans else None

        span = TraceSpan(
            span_id=span_id,
            parent_id=parent_id,
            operation_name=operation_name,
            start_time=datetime.now(timezone.utc),
            attributes=attributes or {}
        )

        self.spans[span_id] = span
        self.active_spans.append(span_id)
        return span_id

    def end_span(self, span_id: str, status: str = "ok", status_message: str = ""):
        """End a span."""
        if span_id in self.spans:
            self.spans[span_id].end_time = datetime.now(timezone.utc)
            self.spans[span_id].status = status
            self.spans[span_id].status_message = status_message

        if span_id in self.active_spans:
            self.active_spans.remove(span_id)

    def set_attribute(self, span_id: str, key: str, value: Any):
        """Set attribute on a span."""
        if span_id in self.spans:
            self.spans[span_id].attributes[key] = value

    def get_span_summary(self) -> Dict[str, Any]:
        """Get summary of all spans."""
        summary = {
            "total_spans": len(self.spans),
            "completed_spans": len([s for s in self.spans.values() if s.end_time]),
            "active_spans": len(self.active_spans),
            "operations": defaultdict(int)
        }

        for span in self.spans.values():
            summary["operations"][span.operation_name] += 1

        return summary


class SimpleMetricsCollector:
    """Simple metrics collector when no external system is available."""

    def __init__(self, max_points: int = 10000):
        self.metrics: deque = deque(maxlen=max_points)
        self.aggregated: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
            "count": 0,
            "sum": 0.0,
            "min": float('inf'),
            "max": float('-inf'),
            "latest": None
        })

    def record_metric(self, name: str, value: float, tags: Dict[str, str] = None):
        """Record a metric point."""
        point = MetricPoint(
            name=name,
            value=value,
            timestamp=datetime.now(timezone.utc),
            tags=tags or {}
        )

        self.metrics.append(point)

        # Update aggregations
        agg = self.aggregated[name]
        agg["count"] += 1
        agg["sum"] += value
        agg["min"] = min(agg["min"], value)
        agg["max"] = max(agg["max"], value)
        agg["latest"] = point

    def get_metric_summary(self, name: str) -> Dict[str, Any]:
        """Get summary for a specific metric."""
        if name not in self.aggregated:
            return {}

        agg = self.aggregated[name]
        return {
            "name": name,
            "count": agg["count"],
            "sum": agg["sum"],
            "average": agg["sum"] / agg["count"] if agg["count"] > 0 else 0,
            "min": agg["min"] if agg["min"] != float('inf') else 0,
            "max": agg["max"] if agg["max"] != float('-inf') else 0,
            "latest_value": agg["latest"].value if agg["latest"] else None,
            "latest_timestamp": agg["latest"].timestamp if agg["latest"] else None
        }

    def get_all_metrics(self) -> Dict[str, Dict[str, Any]]:
        """Get summary of all metrics."""
        return {name: self.get_metric_summary(name) for name in self.aggregated.keys()}


class ObservabilityManager:
    """
    Comprehensive observability manager for the context manager.

    Provides structured logging, metrics collection, and distributed tracing
    with graceful fallback when external systems are not available.
    """

    def __init__(
        self,
        enable_tracing: bool = True,
        enable_metrics: bool = True,
        log_level: str = "INFO",
        tracing_config: Optional[TracingConfig] = None
    ):
        """
        Initialize the observability manager.

        Args:
            enable_tracing: Whether to enable distributed tracing
            enable_metrics: Whether to enable metrics collection
            log_level: Logging level
            tracing_config: Configuration for tracing
        """
        self.enable_tracing = enable_tracing
        self.enable_metrics = enable_metrics
        self.tracing_config = tracing_config or TracingConfig()

        # Set up logging
        self.logger = logging.getLogger("context_manager")
        self.logger.setLevel(getattr(logging, log_level.upper()))

        # Configure console handler if not already configured
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

        # Initialize tracing
        self.tracer = None
        if self.enable_tracing:
            self.tracer = self._setup_tracing()

        # Initialize metrics
        self.metrics_collector = None
        if self.enable_metrics:
            self.metrics_collector = SimpleMetricsCollector()

    def _setup_tracing(self):
        """Set up distributed tracing with OpenTelemetry fallback."""
        try:
            # Try to use OpenTelemetry if available
            from opentelemetry import trace
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import ConsoleSpanExporter, BatchSpanProcessor
            from opentelemetry.sdk.resources import Resource

            # Create resource
            resource = Resource.create({
                "service.name": self.tracing_config.service_name,
                "service.version": self.tracing_config.service_version,
                "environment": self.tracing_config.environment
            })

            # Set up tracer provider
            trace.set_tracer_provider(TracerProvider(resource=resource))
            tracer_provider = trace.get_tracer_provider()

            # Add console exporter if enabled (disabled for clean demo)
            if False:  # self.tracing_config.enable_console_exporter:
                console_exporter = ConsoleSpanExporter()
                span_processor = BatchSpanProcessor(console_exporter)
                tracer_provider.add_span_processor(span_processor)

            # Add OTLP exporter if configured
            if self.tracing_config.enable_otlp_exporter and self.tracing_config.otlp_endpoint:
                try:
                    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
                    otlp_exporter = OTLPSpanExporter(endpoint=self.tracing_config.otlp_endpoint)
                    span_processor = BatchSpanProcessor(otlp_exporter)
                    tracer_provider.add_span_processor(span_processor)
                except ImportError:
                    self.logger.warning("OTLP exporter not available")

            return trace.get_tracer(__name__)

        except ImportError:
            self.logger.info("OpenTelemetry not available, using simple tracer")
            return SimpleTracer()

    @contextmanager
    def trace_context(self, operation_name: str, attributes: Dict[str, Any] = None):
        """
        Context manager for tracing operations.

        Args:
            operation_name: Name of the operation being traced
            attributes: Additional attributes to add to the span

        Yields:
            Span object for setting additional attributes
        """
        if not self.enable_tracing or not self.tracer:
            yield None
            return

        span_id = None
        try:
            if isinstance(self.tracer, SimpleTracer):
                span_id = self.tracer.start_span(operation_name, attributes)
                span = SpanProxy(self.tracer, span_id)
            else:
                # OpenTelemetry tracer
                span = self.tracer.start_span(operation_name)
                if attributes:
                    for key, value in attributes.items():
                        span.set_attribute(key, value)

            yield span

        except Exception as e:
            if isinstance(self.tracer, SimpleTracer) and span_id:
                self.tracer.end_span(span_id, "error", str(e))
            elif hasattr(span, 'set_status'):
                span.set_status("error", str(e))
            raise
        finally:
            if isinstance(self.tracer, SimpleTracer) and span_id:
                self.tracer.end_span(span_id)
            elif hasattr(span, 'end'):
                span.end()

    def record_metric(self, name: str, value: float, tags: Dict[str, str] = None):
        """
        Record a metric value.

        Args:
            name: Metric name
            value: Metric value
            tags: Additional tags for the metric
        """
        if not self.enable_metrics or not self.metrics_collector:
            return

        self.metrics_collector.record_metric(name, value, tags)

    def log_debug(self, message: str, extra: Dict[str, Any] = None):
        """Log a debug message."""
        self.logger.debug(message, extra=extra)

    def log_info(self, message: str, extra: Dict[str, Any] = None):
        """Log an info message."""
        self.logger.info(message, extra=extra)

    def log_warning(self, message: str, extra: Dict[str, Any] = None):
        """Log a warning message."""
        self.logger.warning(message, extra=extra)

    def log_error(self, message: str, extra: Dict[str, Any] = None):
        """Log an error message."""
        self.logger.error(message, extra=extra)

    def log_critical(self, message: str, extra: Dict[str, Any] = None):
        """Log a critical message."""
        self.logger.critical(message, extra=extra)

    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get summary of all collected metrics."""
        if not self.metrics_collector:
            return {}
        return self.metrics_collector.get_all_metrics()

    def get_tracing_summary(self) -> Dict[str, Any]:
        """Get summary of tracing information."""
        if not self.tracer:
            return {}

        if isinstance(self.tracer, SimpleTracer):
            return self.tracer.get_span_summary()

        # For OpenTelemetry, return basic info
        return {
            "tracer_type": "opentelemetry",
            "service_name": self.tracing_config.service_name
        }

    def get_health_status(self) -> Dict[str, Any]:
        """Get overall health status of observability systems."""
        return {
            "tracing_enabled": self.enable_tracing,
            "tracing_available": self.tracer is not None,
            "metrics_enabled": self.enable_metrics,
            "metrics_available": self.metrics_collector is not None,
            "logger_level": self.logger.level,
            "logger_handlers": len(self.logger.handlers)
        }

    def flush(self):
        """Flush any pending observability data."""
        # For now, this is a no-op, but could be used to flush metrics or traces
        pass


class SpanProxy:
    """Proxy for simple tracer spans to match OpenTelemetry interface."""

    def __init__(self, tracer: SimpleTracer, span_id: str):
        self.tracer = tracer
        self.span_id = span_id

    def set_attribute(self, key: str, value: Any):
        """Set an attribute on the span."""
        self.tracer.set_attribute(self.span_id, key, value)

    def set_status(self, status: str, message: str = ""):
        """Set span status."""
        # This will be handled in the context manager
        pass


# Utility functions for common observability patterns

def time_function(func):
    """Decorator to time function execution and record metrics."""
    def wrapper(*args, **kwargs):
        start_time = time.time()
        try:
            result = func(*args, **kwargs)
            duration = time.time() - start_time
            # This would need access to an observability manager instance
            # In practice, this would be injected or accessed through context
            return result
        except Exception as e:
            duration = time.time() - start_time
            # Record error metrics
            raise
    return wrapper


def create_correlation_id() -> str:
    """Create a correlation ID for request tracking."""
    return str(uuid.uuid4())


def format_log_message(message: str, correlation_id: str = None, **kwargs) -> str:
    """Format a log message with structured data."""
    parts = [message]
    if correlation_id:
        parts.append(f"correlation_id={correlation_id}")

    for key, value in kwargs.items():
        parts.append(f"{key}={value}")

    return " | ".join(parts)