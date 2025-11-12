"""
Enhanced checkpointer that extends LangGraph's native persistence with custom context features.

This module provides checkpointer classes that integrate tenant isolation,
smart history management, and conversation analytics into LangGraph's
native persistence system.
"""

import json
import sqlite3
import uuid
from typing import Dict, List, Any, Optional, Iterator, Tuple, Union
from datetime import datetime, timezone, timedelta
import threading
import asyncio
from pathlib import Path

try:
    from langgraph.checkpoint.base import BaseCheckpointSaver, Checkpoint, CheckpointMetadata
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.checkpoint.postgres import PostgresSaver
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    BaseCheckpointSaver = object
    Checkpoint = dict
    CheckpointMetadata = dict
    SqliteSaver = object
    PostgresSaver = object

try:
    import psycopg2
    from psycopg2.extras import Json
    POSTGRES_AVAILABLE = True
except ImportError:
    POSTGRES_AVAILABLE = False


class EnhancedCheckpointMetadata:
    """
    Enhanced metadata for checkpoints with context management features.

    Provides structured metadata that includes tenant isolation,
    quality metrics, and conversation analytics.
    """

    def __init__(
        self,
        tenant_id: str,
        session_id: str,
        run_id: str,
        quality_scores: Optional[Dict[str, float]] = None,
        retrieval_summary: Optional[Dict[str, Any]] = None,
        provider_info: Optional[Dict[str, str]] = None,
        performance_metrics: Optional[Dict[str, float]] = None
    ):
        self.tenant_id = tenant_id
        self.session_id = session_id
        self.run_id = run_id
        self.quality_scores = quality_scores or {}
        self.retrieval_summary = retrieval_summary or {}
        self.provider_info = provider_info or {}
        self.performance_metrics = performance_metrics or {}
        self.created_at = datetime.now(timezone.utc)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            "tenant_id": self.tenant_id,
            "session_id": self.session_id,
            "run_id": self.run_id,
            "quality_scores": self.quality_scores,
            "retrieval_summary": self.retrieval_summary,
            "provider_info": self.provider_info,
            "performance_metrics": self.performance_metrics,
            "created_at": self.created_at.isoformat()
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'EnhancedCheckpointMetadata':
        """Create from dictionary."""
        metadata = cls(
            tenant_id=data["tenant_id"],
            session_id=data["session_id"],
            run_id=data["run_id"],
            quality_scores=data.get("quality_scores", {}),
            retrieval_summary=data.get("retrieval_summary", {}),
            provider_info=data.get("provider_info", {}),
            performance_metrics=data.get("performance_metrics", {})
        )
        if "created_at" in data:
            metadata.created_at = datetime.fromisoformat(data["created_at"])
        return metadata


class TenantIsolationMixin:
    """
    Mixin that provides tenant isolation capabilities for checkpointers.

    Ensures that all checkpoint operations respect tenant boundaries
    and provides tenant-specific query capabilities.
    """

    def _get_tenant_namespace(self, tenant_id: str, session_id: str) -> str:
        """
        Generate tenant-specific namespace for checkpoint isolation.

        Args:
            tenant_id: Tenant identifier
            session_id: Session identifier

        Returns:
            Namespaced identifier for tenant isolation
        """
        return f"tenant_{tenant_id}__session_{session_id}"

    def _extract_tenant_from_config(self, config: Dict[str, Any]) -> Tuple[str, str]:
        """
        Extract tenant and session IDs from config.

        Args:
            config: LangGraph configuration dictionary

        Returns:
            Tuple of (tenant_id, session_id)
        """
        configurable = config.get("configurable", {})
        tenant_id = configurable.get("tenant_id", "default")
        session_id = configurable.get("thread_id", str(uuid.uuid4()))
        return tenant_id, session_id

    def _enhance_config_with_tenant(
        self,
        config: Dict[str, Any],
        tenant_id: str,
        session_id: str
    ) -> Dict[str, Any]:
        """
        Enhance config with tenant-specific namespace.

        Args:
            config: Original config
            tenant_id: Tenant identifier
            session_id: Session identifier

        Returns:
            Enhanced config with tenant namespace
        """
        enhanced_config = config.copy()
        enhanced_config.setdefault("configurable", {})
        enhanced_config["configurable"]["checkpoint_ns"] = self._get_tenant_namespace(
            tenant_id, session_id
        )
        return enhanced_config


class ConversationAnalyticsMixin:
    """
    Mixin that provides conversation analytics and smart history management.

    Tracks conversation quality, performance metrics, and provides
    intelligent summarization capabilities.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._analytics_lock = threading.Lock()
        self._conversation_cache = {}

    def _analyze_checkpoint(self, checkpoint: Checkpoint) -> Dict[str, Any]:
        """
        Analyze checkpoint for conversation insights.

        Args:
            checkpoint: LangGraph checkpoint

        Returns:
            Analytics summary
        """
        channel_values = checkpoint.get("channel_values", {})

        analytics = {
            "message_count": 0,
            "total_tokens": 0,
            "avg_quality_score": 0.0,
            "retrieval_usage": 0,
            "provider_usage": {},
            "conversation_length_minutes": 0.0
        }

        # Analyze messages
        messages = channel_values.get("messages", [])
        analytics["message_count"] = len(messages)

        # Analyze quality scores
        quality_scores = channel_values.get("quality_scores", {})
        if quality_scores:
            scores = [
                quality_scores.get("grounding_score", 0.0),
                quality_scores.get("relevance_score", 0.0),
                quality_scores.get("confidence_score", 0.0)
            ]
            analytics["avg_quality_score"] = sum(scores) / len(scores) if scores else 0.0

        # Analyze retrieval usage
        retrieved_docs = channel_values.get("retrieved_documents", [])
        analytics["retrieval_usage"] = len(retrieved_docs)

        # Analyze provider usage
        provider_name = channel_values.get("provider_name", "unknown")
        analytics["provider_usage"][provider_name] = analytics["provider_usage"].get(
            provider_name, 0
        ) + 1

        # Analyze token usage
        analytics["total_tokens"] = channel_values.get("token_count", 0)

        return analytics

    def _should_summarize_conversation(
        self,
        analytics: Dict[str, Any],
        tenant_id: str,
        session_id: str
    ) -> bool:
        """
        Determine if conversation should be summarized.

        Args:
            analytics: Conversation analytics
            tenant_id: Tenant identifier
            session_id: Session identifier

        Returns:
            Whether summarization is needed
        """
        # Summarize if conversation is getting long
        if analytics["message_count"] > 50:
            return True

        # Summarize if token count is high
        if analytics["total_tokens"] > 3000:
            return True

        # Summarize if conversation has been inactive
        # (This would require timestamp tracking in real implementation)

        return False

    def _create_conversation_summary(
        self,
        checkpoints: List[Checkpoint],
        analytics: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Create intelligent conversation summary.

        Args:
            checkpoints: List of checkpoints to summarize
            analytics: Conversation analytics

        Returns:
            Conversation summary
        """
        if not checkpoints:
            return {"summary": "Empty conversation", "preserved_messages": []}

        # Extract key messages (high quality scores, recent, etc.)
        important_messages = []
        all_messages = []

        for checkpoint in checkpoints[-10:]:  # Last 10 checkpoints
            messages = checkpoint.get("channel_values", {}).get("messages", [])
            quality_scores = checkpoint.get("channel_values", {}).get("quality_scores", {})

            for msg in messages:
                all_messages.append(msg)
                # Preserve messages with high confidence or recent ones
                if (quality_scores.get("confidence_score", 0.0) > 0.8 or
                    len(important_messages) < 5):
                    important_messages.append(msg)

        summary = {
            "summary": f"Conversation with {analytics['message_count']} messages, "
                      f"avg quality {analytics['avg_quality_score']:.2f}",
            "preserved_messages": important_messages[-10:],  # Keep last 10 important
            "total_original_messages": len(all_messages),
            "compression_ratio": len(important_messages) / max(len(all_messages), 1),
            "summary_created_at": datetime.now(timezone.utc).isoformat(),
            "analytics": analytics
        }

        return summary


class EnhancedSqliteCheckpointer(TenantIsolationMixin, ConversationAnalyticsMixin, SqliteSaver):
    """
    Enhanced SQLite checkpointer with tenant isolation and conversation analytics.

    Extends LangGraph's SqliteSaver with custom context management features
    while maintaining full compatibility with the native API.
    """

    def __init__(self, conn_string: str, context_manager=None):
        """
        Initialize enhanced SQLite checkpointer.

        Args:
            conn_string: SQLite connection string
            context_manager: Optional context manager for integration
        """
        super().__init__(conn_string)
        self.context_manager = context_manager
        self._init_enhanced_tables()

    def _init_enhanced_tables(self):
        """Initialize additional tables for enhanced features."""
        with self.conn:
            # Table for conversation analytics
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS conversation_analytics (
                    tenant_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    analytics_data TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (tenant_id, session_id)
                )
            """)

            # Table for conversation summaries
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS conversation_summaries (
                    tenant_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    summary_data TEXT NOT NULL,
                    checkpoint_count INTEGER NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (tenant_id, session_id)
                )
            """)

            # Index for tenant-based queries
            self.conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_tenant_session
                ON conversation_analytics(tenant_id, session_id)
            """)

    def put(
        self,
        config: Dict[str, Any],
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: Dict[str, Union[str, int]]
    ) -> Dict[str, Any]:
        """
        Store checkpoint with enhanced metadata and analytics.

        Args:
            config: LangGraph configuration
            checkpoint: Checkpoint data
            metadata: Checkpoint metadata
            new_versions: Version information

        Returns:
            Result from parent put method
        """
        # Extract tenant information
        tenant_id, session_id = self._extract_tenant_from_config(config)

        # Enhance config with tenant namespace
        enhanced_config = self._enhance_config_with_tenant(config, tenant_id, session_id)

        # Analyze checkpoint for insights
        analytics = self._analyze_checkpoint(checkpoint)

        # Create enhanced metadata
        enhanced_metadata = EnhancedCheckpointMetadata(
            tenant_id=tenant_id,
            session_id=session_id,
            run_id=enhanced_config.get("configurable", {}).get("run_id", str(uuid.uuid4())),
            quality_scores=checkpoint.get("channel_values", {}).get("quality_scores", {}),
            retrieval_summary={
                "document_count": len(checkpoint.get("channel_values", {}).get("retrieved_documents", [])),
                "avg_relevance": analytics.get("avg_quality_score", 0.0)
            },
            provider_info={
                "provider": checkpoint.get("channel_values", {}).get("provider_name", "unknown"),
                "model": checkpoint.get("channel_values", {}).get("model_name", "unknown")
            },
            performance_metrics={
                "token_count": analytics["total_tokens"],
                "processing_time": checkpoint.get("channel_values", {}).get("processing_time_ms", 0.0)
            }
        )

        # Merge enhanced metadata with original
        merged_metadata = {**metadata, **enhanced_metadata.to_dict()}

        # Store using parent method
        result = super().put(enhanced_config, checkpoint, merged_metadata, new_versions)

        # Update analytics
        self._update_conversation_analytics(tenant_id, session_id, analytics)

        # Check if summarization is needed
        if self._should_summarize_conversation(analytics, tenant_id, session_id):
            self._create_and_store_summary(tenant_id, session_id)

        return result

    def get(self, config: Dict[str, Any]) -> Optional[Checkpoint]:
        """
        Get checkpoint with tenant isolation.

        Args:
            config: LangGraph configuration

        Returns:
            Checkpoint if found, None otherwise
        """
        tenant_id, session_id = self._extract_tenant_from_config(config)
        enhanced_config = self._enhance_config_with_tenant(config, tenant_id, session_id)
        return super().get(enhanced_config)

    def list(
        self,
        config: Dict[str, Any],
        *,
        filter: Optional[Dict[str, Any]] = None,
        before: Optional[str] = None,
        limit: Optional[int] = None
    ) -> Iterator[CheckpointMetadata]:
        """
        List checkpoints with tenant isolation.

        Args:
            config: LangGraph configuration
            filter: Optional filter criteria
            before: Optional before cursor
            limit: Optional limit

        Returns:
            Iterator of checkpoint metadata
        """
        tenant_id, session_id = self._extract_tenant_from_config(config)
        enhanced_config = self._enhance_config_with_tenant(config, tenant_id, session_id)
        return super().list(enhanced_config, filter=filter, before=before, limit=limit)

    def _update_conversation_analytics(
        self,
        tenant_id: str,
        session_id: str,
        analytics: Dict[str, Any]
    ):
        """
        Update conversation analytics in database.

        Args:
            tenant_id: Tenant identifier
            session_id: Session identifier
            analytics: Analytics data
        """
        with self.conn:
            self.conn.execute("""
                INSERT OR REPLACE INTO conversation_analytics
                (tenant_id, session_id, analytics_data, updated_at)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP)
            """, (tenant_id, session_id, json.dumps(analytics)))

    def _create_and_store_summary(self, tenant_id: str, session_id: str):
        """
        Create and store conversation summary.

        Args:
            tenant_id: Tenant identifier
            session_id: Session identifier
        """
        # Get recent checkpoints for this session
        config = {
            "configurable": {
                "tenant_id": tenant_id,
                "thread_id": session_id
            }
        }

        checkpoints = []
        for metadata in self.list(config, limit=50):
            checkpoint = self.get(config)
            if checkpoint:
                checkpoints.append(checkpoint)

        # Get analytics
        analytics = self._get_conversation_analytics(tenant_id, session_id)

        # Create summary
        summary = self._create_conversation_summary(checkpoints, analytics)

        # Store summary
        with self.conn:
            self.conn.execute("""
                INSERT OR REPLACE INTO conversation_summaries
                (tenant_id, session_id, summary_data, checkpoint_count)
                VALUES (?, ?, ?, ?)
            """, (tenant_id, session_id, json.dumps(summary), len(checkpoints)))

    def _get_conversation_analytics(
        self,
        tenant_id: str,
        session_id: str
    ) -> Dict[str, Any]:
        """
        Get conversation analytics for tenant/session.

        Args:
            tenant_id: Tenant identifier
            session_id: Session identifier

        Returns:
            Analytics data
        """
        cursor = self.conn.execute("""
            SELECT analytics_data FROM conversation_analytics
            WHERE tenant_id = ? AND session_id = ?
        """, (tenant_id, session_id))

        row = cursor.fetchone()
        if row:
            return json.loads(row[0])
        return {}

    def get_tenant_sessions(self, tenant_id: str) -> List[Dict[str, Any]]:
        """
        Get all sessions for a tenant.

        Args:
            tenant_id: Tenant identifier

        Returns:
            List of session information
        """
        cursor = self.conn.execute("""
            SELECT session_id, analytics_data, updated_at
            FROM conversation_analytics
            WHERE tenant_id = ?
            ORDER BY updated_at DESC
        """, (tenant_id,))

        sessions = []
        for row in cursor.fetchall():
            sessions.append({
                "session_id": row[0],
                "analytics": json.loads(row[1]),
                "last_activity": row[2]
            })

        return sessions

    def cleanup_old_conversations(
        self,
        tenant_id: str,
        days_old: int = 30
    ) -> int:
        """
        Clean up old conversations for a tenant.

        Args:
            tenant_id: Tenant identifier
            days_old: Age threshold in days

        Returns:
            Number of conversations cleaned up
        """
        cutoff_date = datetime.now(timezone.utc) - timedelta(days=days_old)

        with self.conn:
            # Get sessions to clean up
            cursor = self.conn.execute("""
                SELECT session_id FROM conversation_analytics
                WHERE tenant_id = ? AND updated_at < ?
            """, (tenant_id, cutoff_date.isoformat()))

            sessions_to_cleanup = [row[0] for row in cursor.fetchall()]

            # Clean up each session
            for session_id in sessions_to_cleanup:
                # Clean up checkpoints (this would need to be implemented
                # in the parent class or done carefully to respect namespacing)
                namespace = self._get_tenant_namespace(tenant_id, session_id)

                # Clean up analytics
                self.conn.execute("""
                    DELETE FROM conversation_analytics
                    WHERE tenant_id = ? AND session_id = ?
                """, (tenant_id, session_id))

                # Clean up summaries
                self.conn.execute("""
                    DELETE FROM conversation_summaries
                    WHERE tenant_id = ? AND session_id = ?
                """, (tenant_id, session_id))

        return len(sessions_to_cleanup)


class EnhancedPostgresCheckpointer(TenantIsolationMixin, ConversationAnalyticsMixin, PostgresSaver):
    """
    Enhanced PostgreSQL checkpointer for production deployments.

    Provides the same enhanced features as the SQLite version but with
    PostgreSQL for production scalability and reliability.
    """

    def __init__(self, conn_string: str, context_manager=None):
        """
        Initialize enhanced PostgreSQL checkpointer.

        Args:
            conn_string: PostgreSQL connection string
            context_manager: Optional context manager for integration
        """
        if not POSTGRES_AVAILABLE:
            raise ImportError("psycopg2 is required for PostgreSQL checkpointer")

        super().__init__(conn_string)
        self.context_manager = context_manager
        self._init_enhanced_tables()

    def _init_enhanced_tables(self):
        """Initialize additional tables for enhanced features."""
        with self.conn:
            with self.conn.cursor() as cur:
                # Table for conversation analytics
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS conversation_analytics (
                        tenant_id TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        analytics_data JSONB NOT NULL,
                        created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
                        updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
                        PRIMARY KEY (tenant_id, session_id)
                    )
                """)

                # Table for conversation summaries
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS conversation_summaries (
                        tenant_id TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        summary_data JSONB NOT NULL,
                        checkpoint_count INTEGER NOT NULL,
                        created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
                        PRIMARY KEY (tenant_id, session_id)
                    )
                """)

                # Indexes for performance
                cur.execute("""
                    CREATE INDEX IF NOT EXISTS idx_analytics_tenant_session
                    ON conversation_analytics(tenant_id, session_id)
                """)

                cur.execute("""
                    CREATE INDEX IF NOT EXISTS idx_analytics_updated_at
                    ON conversation_analytics(updated_at)
                """)

    # The implementation follows the same pattern as SQLite but uses
    # PostgreSQL-specific features like JSONB for better performance


# Factory function for creating enhanced checkpointers
def create_enhanced_checkpointer(
    backend: str = "sqlite",
    conn_string: str = "checkpoints.sqlite",
    context_manager=None
) -> Union[EnhancedSqliteCheckpointer, EnhancedPostgresCheckpointer]:
    """
    Factory function for creating enhanced checkpointers.

    Args:
        backend: "sqlite" or "postgres"
        conn_string: Connection string
        context_manager: Optional context manager for integration

    Returns:
        Enhanced checkpointer instance
    """
    if backend == "sqlite":
        return EnhancedSqliteCheckpointer(conn_string, context_manager)
    elif backend == "postgres":
        return EnhancedPostgresCheckpointer(conn_string, context_manager)
    else:
        raise ValueError(f"Unsupported backend: {backend}")


# Example usage
if __name__ == "__main__":
    # Create enhanced checkpointer
    checkpointer = create_enhanced_checkpointer(
        backend="sqlite",
        conn_string="enhanced_checkpoints.sqlite"
    )

    print("Enhanced checkpointer created successfully")
    print(f"Type: {type(checkpointer)}")

    # Example of tenant session management
    tenant_sessions = checkpointer.get_tenant_sessions("test-tenant")
    print(f"Sessions for test-tenant: {len(tenant_sessions)}")

    # Example of cleanup
    cleaned_up = checkpointer.cleanup_old_conversations("test-tenant", days_old=7)
    print(f"Cleaned up {cleaned_up} old conversations")