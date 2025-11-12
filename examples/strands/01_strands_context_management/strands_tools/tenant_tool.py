"""
Multi-Tenancy Tool for AWS Strands.

This tool provides multi-tenant data isolation and management
capabilities for the Strands integration.
"""

import json
import logging
from typing import Dict, List, Optional, Any
from datetime import datetime

# Strands will be imported when available
try:
    from strands import tool
except ImportError:
    # Fallback for development/testing
    def tool(func):
        func._is_strands_tool = True
        return func

from ..shared import (
    create_tenant_id,
    validate_tenant_access,
    format_session_id,
    parse_session_id
)

logger = logging.getLogger(__name__)


class TenantToolConfig:
    """Configuration for the tenant management tool."""

    def __init__(self, enable_strict_isolation: bool = True, default_tenant: str = "default"):
        self.enable_strict_isolation = enable_strict_isolation
        self.default_tenant = default_tenant


# Global tenant registry and statistics
_tenant_registry: Dict[str, Dict[str, Any]] = {}
_tenant_stats: Dict[str, Dict[str, Any]] = {}
_tool_config: Optional[TenantToolConfig] = None


def initialize_tenant_tool(config: TenantToolConfig) -> None:
    """Initialize the tenant management tool."""
    global _tool_config
    _tool_config = config
    logger.info("Tenant management tool initialized")


@tool
def validate_tenant_access(
    tenant_id: str,
    user_id: str,
    operation: str = "read",
    resource_type: str = "documents"
) -> str:
    """
    Validate that a user has access to perform an operation on a tenant's resources.

    This tool ensures proper multi-tenant data isolation by checking access permissions
    before allowing operations on tenant-specific data like documents, sessions, or configurations.

    Args:
        tenant_id: Tenant identifier to validate access for
        user_id: User identifier requesting access
        operation: Type of operation (read, write, delete, admin)
        resource_type: Type of resource being accessed (documents, sessions, profiles, stats)

    Returns:
        JSON string containing:
        - access_granted: Whether access is allowed
        - tenant_info: Information about the tenant
        - user_permissions: User's permissions for this tenant
        - access_details: Details about the access decision

    Example:
        result = validate_tenant_access("company_abc", "user123", "write", "documents")
    """

    try:
        # Initialize tenant if not exists
        if tenant_id not in _tenant_registry:
            _initialize_tenant(tenant_id)

        # Check basic access
        has_access = validate_tenant_access(tenant_id, user_id, operation)

        # Get tenant info
        tenant_info = _tenant_registry.get(tenant_id, {})

        # Determine user permissions (simplified for demo)
        user_permissions = _get_user_permissions(tenant_id, user_id)

        # Check resource-specific permissions
        resource_access = _check_resource_access(user_permissions, resource_type, operation)

        access_granted = has_access and resource_access

        response = {
            "access_granted": access_granted,
            "tenant_info": {
                "tenant_id": tenant_id,
                "created_at": tenant_info.get("created_at"),
                "status": tenant_info.get("status", "active"),
                "user_count": len(tenant_info.get("users", []))
            },
            "user_permissions": user_permissions,
            "access_details": {
                "operation": operation,
                "resource_type": resource_type,
                "basic_access": has_access,
                "resource_access": resource_access,
                "access_level": _determine_access_level(user_permissions)
            },
            "security_info": {
                "strict_isolation": _tool_config.enable_strict_isolation if _tool_config else True,
                "audit_logged": True,
                "access_time": datetime.now().isoformat()
            }
        }

        # Log access attempt
        _log_access_attempt(tenant_id, user_id, operation, resource_type, access_granted)

        return json.dumps(response, indent=2)

    except Exception as e:
        logger.error(f"Access validation failed: {e}")
        error_response = {
            "access_granted": False,
            "error": str(e),
            "tenant_id": tenant_id,
            "user_id": user_id
        }
        return json.dumps(error_response, indent=2)


@tool
def create_tenant_session(
    tenant_id: str,
    user_id: str,
    session_metadata: Optional[str] = None  # JSON string
) -> str:
    """
    Create a new tenant-isolated session for Strands agent interaction.

    Args:
        tenant_id: Tenant identifier for data isolation
        user_id: User identifier within the tenant
        session_metadata: Optional JSON string with session metadata

    Returns:
        JSON string containing:
        - session_id: Formatted session ID for use with Strands
        - tenant_info: Tenant context information
        - session_metadata: Session configuration and metadata

    Example:
        metadata = json.dumps({"purpose": "customer_support", "priority": "high"})
        result = create_tenant_session("company_abc", "user123", metadata)
    """

    try:
        # Initialize tenant if not exists
        if tenant_id not in _tenant_registry:
            _initialize_tenant(tenant_id)

        # Parse metadata
        metadata = {}
        if session_metadata:
            try:
                metadata = json.loads(session_metadata)
            except json.JSONDecodeError:
                logger.warning("Invalid session metadata JSON, using empty metadata")

        # Create formatted session ID
        session_id = format_session_id(tenant_id, user_id)

        # Add user to tenant if not exists
        _add_user_to_tenant(tenant_id, user_id)

        # Update tenant statistics
        _update_tenant_stats(tenant_id, "session_created")

        response = {
            "session_id": session_id,
            "tenant_info": {
                "tenant_id": tenant_id,
                "isolation_level": "strict" if _tool_config and _tool_config.enable_strict_isolation else "basic",
                "status": "active"
            },
            "session_metadata": {
                "created_at": datetime.now().isoformat(),
                "user_id": user_id,
                "tenant_id": tenant_id,
                "session_type": metadata.get("purpose", "general"),
                "priority": metadata.get("priority", "normal"),
                **metadata
            },
            "usage_instructions": {
                "strands_session_manager": "Use this session_id with Strands S3SessionManager or FileSessionManager",
                "context_isolation": "All retrieval and history will be isolated to this tenant",
                "profile_recommendations": _get_profile_recommendations_for_tenant(tenant_id)
            }
        }

        logger.info(f"Created session for tenant {tenant_id}, user {user_id}")
        return json.dumps(response, indent=2)

    except Exception as e:
        logger.error(f"Session creation failed: {e}")
        error_response = {
            "error": str(e),
            "tenant_id": tenant_id,
            "user_id": user_id
        }
        return json.dumps(error_response, indent=2)


@tool
def get_tenant_stats(tenant_id: str, include_users: bool = False) -> str:
    """
    Get statistics and information about a tenant.

    Args:
        tenant_id: Tenant identifier to get stats for
        include_users: Whether to include user list in response

    Returns:
        JSON string with tenant statistics and activity information

    Example:
        stats = get_tenant_stats("company_abc", include_users=True)
    """

    try:
        # Check if tenant exists
        if tenant_id not in _tenant_registry:
            return json.dumps({
                "error": f"Tenant {tenant_id} not found",
                "tenant_exists": False,
                "available_tenants": list(_tenant_registry.keys())
            }, indent=2)

        tenant_info = _tenant_registry[tenant_id]
        tenant_stats = _tenant_stats.get(tenant_id, {})

        response = {
            "tenant_id": tenant_id,
            "tenant_info": {
                "status": tenant_info.get("status", "active"),
                "created_at": tenant_info.get("created_at"),
                "last_activity": tenant_info.get("last_activity"),
                "configuration": tenant_info.get("configuration", {})
            },
            "usage_statistics": {
                "sessions_created": tenant_stats.get("sessions_created", 0),
                "documents_added": tenant_stats.get("documents_added", 0),
                "queries_processed": tenant_stats.get("queries_processed", 0),
                "quality_validations": tenant_stats.get("quality_validations", 0)
            },
            "resource_usage": {
                "active_users": len(tenant_info.get("users", [])),
                "document_collections": tenant_stats.get("document_collections", 0),
                "storage_used": tenant_stats.get("storage_used", "unknown")
            },
            "security_info": {
                "isolation_level": "strict" if _tool_config and _tool_config.enable_strict_isolation else "basic",
                "access_controls": "enabled",
                "audit_trail": "enabled"
            }
        }

        # Include user list if requested
        if include_users:
            users = tenant_info.get("users", [])
            response["users"] = [
                {
                    "user_id": user_id,
                    "added_at": user_data.get("added_at"),
                    "last_activity": user_data.get("last_activity"),
                    "permissions": user_data.get("permissions", ["read"])
                }
                for user_id, user_data in users.items() if isinstance(users, dict)
            ]

        return json.dumps(response, indent=2)

    except Exception as e:
        logger.error(f"Failed to get tenant stats: {e}")
        return json.dumps({"error": str(e)}, indent=2)


@tool
def list_tenant_sessions(tenant_id: str, user_id: Optional[str] = None) -> str:
    """
    List active sessions for a tenant, optionally filtered by user.

    Args:
        tenant_id: Tenant identifier
        user_id: Optional user filter

    Returns:
        JSON string with session information

    Example:
        sessions = list_tenant_sessions("company_abc")
        user_sessions = list_tenant_sessions("company_abc", "user123")
    """

    try:
        # For demo purposes, we'll simulate session listing
        # In a real implementation, this would query the actual session store

        tenant_info = _tenant_registry.get(tenant_id, {})
        if not tenant_info:
            return json.dumps({
                "error": f"Tenant {tenant_id} not found",
                "tenant_exists": False
            }, indent=2)

        # Simulate active sessions
        sessions = []
        users = tenant_info.get("users", {})

        for uid, user_data in users.items():
            if user_id is None or uid == user_id:
                # Generate example session for each user
                session_id = format_session_id(tenant_id, uid)
                sessions.append({
                    "session_id": session_id,
                    "user_id": uid,
                    "created_at": user_data.get("last_activity", datetime.now().isoformat()),
                    "status": "active",
                    "metadata": {
                        "tenant_id": tenant_id,
                        "session_type": "general"
                    }
                })

        response = {
            "tenant_id": tenant_id,
            "user_filter": user_id,
            "sessions": sessions,
            "total_sessions": len(sessions),
            "active_sessions": len([s for s in sessions if s["status"] == "active"])
        }

        return json.dumps(response, indent=2)

    except Exception as e:
        logger.error(f"Failed to list sessions: {e}")
        return json.dumps({"error": str(e)}, indent=2)


@tool
def parse_tenant_session_id(session_id: str) -> str:
    """
    Parse a formatted session ID to extract tenant and user information.

    Args:
        session_id: Formatted session ID from create_tenant_session

    Returns:
        JSON string with parsed session components

    Example:
        info = parse_tenant_session_id("tenant_abc123:user456:uuid-session-id")
    """

    try:
        parsed = parse_session_id(session_id)

        response = {
            "original_session_id": session_id,
            "parsed_components": parsed,
            "tenant_info": {
                "tenant_id": parsed["tenant_id"],
                "exists": parsed["tenant_id"] in _tenant_registry,
                "status": _tenant_registry.get(parsed["tenant_id"], {}).get("status", "unknown")
            },
            "user_info": {
                "user_id": parsed["user_id"],
                "is_tenant_member": _is_user_in_tenant(parsed["tenant_id"], parsed["user_id"])
            },
            "session_info": {
                "session_component": parsed["session_id"],
                "is_valid_format": len(parsed["session_id"]) > 0
            }
        }

        return json.dumps(response, indent=2)

    except Exception as e:
        logger.error(f"Failed to parse session ID: {e}")
        return json.dumps({
            "error": str(e),
            "original_session_id": session_id
        }, indent=2)


# Helper functions
def _initialize_tenant(tenant_id: str) -> None:
    """Initialize a new tenant in the registry."""
    if tenant_id not in _tenant_registry:
        _tenant_registry[tenant_id] = {
            "created_at": datetime.now().isoformat(),
            "status": "active",
            "users": {},
            "configuration": {},
            "last_activity": datetime.now().isoformat()
        }
        _tenant_stats[tenant_id] = {
            "sessions_created": 0,
            "documents_added": 0,
            "queries_processed": 0,
            "quality_validations": 0,
            "document_collections": 0
        }
        logger.info(f"Initialized new tenant: {tenant_id}")


def _add_user_to_tenant(tenant_id: str, user_id: str) -> None:
    """Add a user to a tenant."""
    if tenant_id in _tenant_registry:
        users = _tenant_registry[tenant_id].get("users", {})
        if user_id not in users:
            users[user_id] = {
                "added_at": datetime.now().isoformat(),
                "permissions": ["read", "write"],
                "last_activity": datetime.now().isoformat()
            }
            _tenant_registry[tenant_id]["users"] = users
            logger.info(f"Added user {user_id} to tenant {tenant_id}")


def _get_user_permissions(tenant_id: str, user_id: str) -> List[str]:
    """Get user permissions for a tenant."""
    tenant_info = _tenant_registry.get(tenant_id, {})
    users = tenant_info.get("users", {})
    user_data = users.get(user_id, {})
    return user_data.get("permissions", ["read"])


def _check_resource_access(permissions: List[str], resource_type: str, operation: str) -> bool:
    """Check if user permissions allow access to resource with operation."""
    # Simplified permission checking
    if operation == "read" and "read" in permissions:
        return True
    if operation in ["write", "create"] and "write" in permissions:
        return True
    if operation == "delete" and "delete" in permissions:
        return True
    if operation == "admin" and "admin" in permissions:
        return True
    return False


def _determine_access_level(permissions: List[str]) -> str:
    """Determine overall access level from permissions."""
    if "admin" in permissions:
        return "admin"
    if "delete" in permissions:
        return "full"
    if "write" in permissions:
        return "read_write"
    if "read" in permissions:
        return "read_only"
    return "none"


def _update_tenant_stats(tenant_id: str, stat_type: str) -> None:
    """Update tenant statistics."""
    if tenant_id in _tenant_stats:
        if stat_type in _tenant_stats[tenant_id]:
            _tenant_stats[tenant_id][stat_type] += 1
        else:
            _tenant_stats[tenant_id][stat_type] = 1

        # Update last activity
        if tenant_id in _tenant_registry:
            _tenant_registry[tenant_id]["last_activity"] = datetime.now().isoformat()


def _log_access_attempt(tenant_id: str, user_id: str, operation: str, resource_type: str, granted: bool) -> None:
    """Log access attempt for audit trail."""
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "tenant_id": tenant_id,
        "user_id": user_id,
        "operation": operation,
        "resource_type": resource_type,
        "access_granted": granted
    }
    logger.info(f"Access attempt: {log_entry}")


def _get_profile_recommendations_for_tenant(tenant_id: str) -> List[str]:
    """Get profile recommendations based on tenant characteristics."""
    # This could be enhanced based on tenant usage patterns
    return ["conversational", "knowledge_heavy"]


def _is_user_in_tenant(tenant_id: str, user_id: str) -> bool:
    """Check if user is a member of the tenant."""
    tenant_info = _tenant_registry.get(tenant_id, {})
    users = tenant_info.get("users", {})
    return user_id in users


# Tool registration helper
def get_tenant_tools() -> List[Any]:
    """Get list of all tenant tools for Strands agent registration."""
    return [
        validate_tenant_access,
        create_tenant_session,
        get_tenant_stats,
        list_tenant_sessions,
        parse_tenant_session_id
    ]