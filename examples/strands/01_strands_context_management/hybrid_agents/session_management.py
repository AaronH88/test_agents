"""
Session Management for Strands + Custom Context Integration.

This module provides enhanced session management that combines Strands'
built-in session capabilities with custom multi-tenancy and context features.
"""

import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from datetime import datetime, timedelta

# Strands will be imported when available
try:
    from strands.session_managers import S3SessionManager, FileSessionManager
    STRANDS_AVAILABLE = True
except ImportError:
    STRANDS_AVAILABLE = False

from ..shared import format_session_id, parse_session_id

logger = logging.getLogger(__name__)


@dataclass
class StrandsSessionConfig:
    """Configuration for Strands session management."""

    # Storage Configuration
    manager_type: str = "file"  # "file", "s3"
    storage_path: str = "./sessions"
    s3_bucket: Optional[str] = None
    s3_prefix: str = "sessions/"

    # Multi-tenancy
    enable_tenant_isolation: bool = True
    tenant_id: str = "default"

    # Session Lifecycle
    session_timeout: int = 3600  # seconds
    auto_cleanup: bool = True
    max_sessions_per_tenant: int = 100

    # Context Integration
    preserve_context_metadata: bool = True
    track_quality_metrics: bool = True
    track_profile_usage: bool = True


def create_tenant_session_manager(config: StrandsSessionConfig) -> Any:
    """
    Create a Strands session manager with enhanced multi-tenant capabilities.

    Args:
        config: Session management configuration

    Returns:
        Configured Strands session manager with tenant isolation

    Example:
        config = StrandsSessionConfig(
            manager_type="s3",
            s3_bucket="my-agent-sessions",
            tenant_id="company_abc",
            enable_tenant_isolation=True
        )
        session_manager = create_tenant_session_manager(config)
    """

    if not STRANDS_AVAILABLE:
        logger.warning("Strands not available, returning mock session manager")
        return MockSessionManager(config)

    try:
        if config.manager_type == "s3":
            if not config.s3_bucket:
                raise ValueError("S3 bucket required for S3 session manager")

            # Tenant-isolated S3 prefix
            tenant_prefix = f"{config.s3_prefix}{config.tenant_id}/" if config.enable_tenant_isolation else config.s3_prefix

            session_manager = S3SessionManager(
                bucket_name=config.s3_bucket,
                prefix=tenant_prefix
            )

        elif config.manager_type == "file":
            # Tenant-isolated file path
            tenant_path = f"{config.storage_path}/{config.tenant_id}" if config.enable_tenant_isolation else config.storage_path

            session_manager = FileSessionManager(
                sessions_dir=tenant_path
            )

        else:
            raise ValueError(f"Unsupported session manager type: {config.manager_type}")

        # Enhance with custom capabilities
        enhanced_manager = EnhancedSessionManager(session_manager, config)

        logger.info(f"Created tenant session manager: {config.manager_type} for tenant {config.tenant_id}")
        return enhanced_manager

    except Exception as e:
        logger.error(f"Failed to create session manager: {e}")
        raise


class EnhancedSessionManager:
    """
    Enhanced session manager that wraps Strands session managers with
    additional capabilities for multi-tenancy and context management.
    """

    def __init__(self, base_manager: Any, config: StrandsSessionConfig):
        self.base_manager = base_manager
        self.config = config
        self._session_metadata: Dict[str, Dict[str, Any]] = {}
        self._session_activity: Dict[str, datetime] = {}

    def create_session(self, user_id: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        """Create a new tenant-isolated session."""

        # Generate tenant-aware session ID
        session_id = format_session_id(self.config.tenant_id, user_id)

        # Store metadata
        if self.config.preserve_context_metadata:
            self._session_metadata[session_id] = {
                "tenant_id": self.config.tenant_id,
                "user_id": user_id,
                "created_at": datetime.now().isoformat(),
                "last_activity": datetime.now().isoformat(),
                "profile_usage": {},
                "quality_metrics": {},
                **(metadata or {})
            }

        # Track activity
        self._session_activity[session_id] = datetime.now()

        logger.info(f"Created session {session_id} for tenant {self.config.tenant_id}, user {user_id}")
        return session_id

    def get_session_info(self, session_id: str) -> Dict[str, Any]:
        """Get comprehensive session information."""

        # Parse session ID
        parsed = parse_session_id(session_id)

        # Get base session info from Strands
        base_info = {}
        try:
            # This would call the actual Strands session manager
            # base_info = self.base_manager.get_session(session_id)
            pass
        except Exception as e:
            logger.warning(f"Could not get base session info: {e}")

        # Get enhanced metadata
        metadata = self._session_metadata.get(session_id, {})
        last_activity = self._session_activity.get(session_id)

        return {
            "session_id": session_id,
            "parsed_components": parsed,
            "tenant_id": parsed["tenant_id"],
            "user_id": parsed["user_id"],
            "metadata": metadata,
            "last_activity": last_activity.isoformat() if last_activity else None,
            "is_active": self._is_session_active(session_id),
            "base_session_info": base_info
        }

    def update_session_activity(self, session_id: str, activity_type: str, details: Optional[Dict[str, Any]] = None) -> None:
        """Update session activity tracking."""

        self._session_activity[session_id] = datetime.now()

        if self.config.preserve_context_metadata and session_id in self._session_metadata:
            self._session_metadata[session_id]["last_activity"] = datetime.now().isoformat()

            # Track specific activities
            if activity_type == "profile_changed" and details:
                profile_usage = self._session_metadata[session_id].setdefault("profile_usage", {})
                profile_name = details.get("profile_name")
                if profile_name:
                    profile_usage[profile_name] = profile_usage.get(profile_name, 0) + 1

            elif activity_type == "quality_validation" and details:
                quality_metrics = self._session_metadata[session_id].setdefault("quality_metrics", {})
                quality_metrics[datetime.now().isoformat()] = details

    def cleanup_expired_sessions(self) -> List[str]:
        """Clean up expired sessions."""

        if not self.config.auto_cleanup:
            return []

        expired_sessions = []
        cutoff_time = datetime.now() - timedelta(seconds=self.config.session_timeout)

        for session_id, last_activity in self._session_activity.items():
            if last_activity < cutoff_time:
                expired_sessions.append(session_id)

        # Remove expired sessions
        for session_id in expired_sessions:
            try:
                self._session_metadata.pop(session_id, None)
                self._session_activity.pop(session_id, None)
                # Also clean up from base manager if possible
                # self.base_manager.delete_session(session_id)
            except Exception as e:
                logger.warning(f"Failed to cleanup session {session_id}: {e}")

        if expired_sessions:
            logger.info(f"Cleaned up {len(expired_sessions)} expired sessions")

        return expired_sessions

    def get_tenant_sessions(self, include_metadata: bool = False) -> List[Dict[str, Any]]:
        """Get all sessions for the current tenant."""

        tenant_sessions = []

        for session_id, activity_time in self._session_activity.items():
            parsed = parse_session_id(session_id)

            if parsed["tenant_id"] == self.config.tenant_id:
                session_info = {
                    "session_id": session_id,
                    "user_id": parsed["user_id"],
                    "last_activity": activity_time.isoformat(),
                    "is_active": self._is_session_active(session_id)
                }

                if include_metadata:
                    session_info["metadata"] = self._session_metadata.get(session_id, {})

                tenant_sessions.append(session_info)

        return tenant_sessions

    def get_session_stats(self) -> Dict[str, Any]:
        """Get statistics about session usage."""

        active_sessions = sum(1 for sid in self._session_activity.keys() if self._is_session_active(sid))
        total_sessions = len(self._session_activity)

        # Profile usage statistics
        profile_stats = {}
        quality_stats = {"validations": 0, "average_confidence": 0.0}

        for metadata in self._session_metadata.values():
            # Profile usage
            for profile, count in metadata.get("profile_usage", {}).items():
                profile_stats[profile] = profile_stats.get(profile, 0) + count

            # Quality metrics
            quality_metrics = metadata.get("quality_metrics", {})
            quality_stats["validations"] += len(quality_metrics)

        return {
            "tenant_id": self.config.tenant_id,
            "total_sessions": total_sessions,
            "active_sessions": active_sessions,
            "expired_sessions": total_sessions - active_sessions,
            "profile_usage": profile_stats,
            "quality_statistics": quality_stats,
            "session_timeout": self.config.session_timeout,
            "auto_cleanup_enabled": self.config.auto_cleanup
        }

    def _is_session_active(self, session_id: str) -> bool:
        """Check if a session is still active."""

        last_activity = self._session_activity.get(session_id)
        if not last_activity:
            return False

        cutoff_time = datetime.now() - timedelta(seconds=self.config.session_timeout)
        return last_activity > cutoff_time

    # Delegate to base session manager
    def __getattr__(self, name):
        """Delegate unknown methods to base session manager."""
        return getattr(self.base_manager, name)


def get_session_info(session_id: str) -> Dict[str, Any]:
    """Get information about a session from its ID."""

    parsed = parse_session_id(session_id)

    return {
        "session_id": session_id,
        "tenant_id": parsed["tenant_id"],
        "user_id": parsed["user_id"],
        "session_component": parsed["session_id"],
        "is_tenant_isolated": ":" in session_id,
        "parsed_successfully": True
    }


def cleanup_sessions(session_manager: EnhancedSessionManager) -> Dict[str, Any]:
    """Clean up expired sessions and return cleanup statistics."""

    if not isinstance(session_manager, EnhancedSessionManager):
        return {"error": "Session manager does not support cleanup"}

    expired_sessions = session_manager.cleanup_expired_sessions()

    return {
        "cleanup_performed": True,
        "expired_sessions_removed": len(expired_sessions),
        "removed_session_ids": expired_sessions,
        "cleanup_time": datetime.now().isoformat()
    }


# Mock session manager for development/testing
class MockSessionManager:
    """Mock session manager for development when Strands is not available."""

    def __init__(self, config: StrandsSessionConfig):
        self.config = config
        self._sessions: Dict[str, Dict[str, Any]] = {}

    def create_session(self, user_id: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        session_id = format_session_id(self.config.tenant_id, user_id)

        self._sessions[session_id] = {
            "tenant_id": self.config.tenant_id,
            "user_id": user_id,
            "created_at": datetime.now().isoformat(),
            "metadata": metadata or {}
        }

        return session_id

    def get_session_info(self, session_id: str) -> Dict[str, Any]:
        return self._sessions.get(session_id, {"error": "Session not found"})