"""
Conversation history management with smart truncation and summarization.

Provides enterprise-grade conversation history management including
smart truncation, automatic summarization, and session management.
"""

import json
import uuid
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timezone
from collections import defaultdict, deque
from enum import Enum


class MessageRole(str, Enum):
    """Message roles in conversation."""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class MessagePriority(str, Enum):
    """Message priority for retention during truncation."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class ConversationMessage:
    """A message in a conversation."""
    message_id: str
    role: MessageRole
    content: str
    timestamp: datetime
    session_id: str
    tenant_id: str

    # Optional fields
    metadata: Dict[str, Any] = field(default_factory=dict)
    token_count: int = 0
    priority: MessagePriority = MessagePriority.MEDIUM
    context_id: Optional[str] = None
    run_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert message to dictionary format."""
        return {
            "message_id": self.message_id,
            "role": self.role.value,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "session_id": self.session_id,
            "tenant_id": self.tenant_id,
            "metadata": self.metadata,
            "token_count": self.token_count,
            "priority": self.priority.value,
            "context_id": self.context_id,
            "run_id": self.run_id
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConversationMessage":
        """Create message from dictionary."""
        return cls(
            message_id=data["message_id"],
            role=MessageRole(data["role"]),
            content=data["content"],
            timestamp=datetime.fromisoformat(data["timestamp"]),
            session_id=data["session_id"],
            tenant_id=data["tenant_id"],
            metadata=data.get("metadata", {}),
            token_count=data.get("token_count", 0),
            priority=MessagePriority(data.get("priority", "medium")),
            context_id=data.get("context_id"),
            run_id=data.get("run_id")
        )


@dataclass
class ConversationSummary:
    """Summary of a conversation or conversation segment."""
    summary_id: str
    session_id: str
    tenant_id: str
    summary_content: str
    message_count: int
    start_time: datetime
    end_time: datetime
    created_at: datetime
    token_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SessionInfo:
    """Information about a conversation session."""
    session_id: str
    tenant_id: str
    created_at: datetime
    last_activity: datetime
    message_count: int
    total_tokens: int
    summary_count: int
    is_active: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


class ConversationHistory:
    """
    In-memory conversation history for a single session.

    Manages messages with smart truncation and prioritization.
    """

    def __init__(
        self,
        session_id: str,
        tenant_id: str,
        max_messages: int = 50,
        max_tokens: int = 4000
    ):
        """
        Initialize conversation history.

        Args:
            session_id: Session identifier
            tenant_id: Tenant identifier
            max_messages: Maximum number of messages to keep
            max_tokens: Maximum token count for conversation
        """
        self.session_id = session_id
        self.tenant_id = tenant_id
        self.max_messages = max_messages
        self.max_tokens = max_tokens

        self.messages: deque = deque(maxlen=max_messages * 2)  # Allow temporary overflow
        self.summaries: List[ConversationSummary] = []
        self.total_tokens = 0
        self.created_at = datetime.now(timezone.utc)
        self.last_activity = self.created_at

    def add_message(self, message: ConversationMessage) -> None:
        """Add a message to the conversation history."""
        # Validate message belongs to this session
        if message.session_id != self.session_id or message.tenant_id != self.tenant_id:
            raise ValueError("Message does not belong to this session")

        self.messages.append(message)
        self.total_tokens += message.token_count
        self.last_activity = datetime.now(timezone.utc)

        # Check if truncation is needed
        if len(self.messages) > self.max_messages or self.total_tokens > self.max_tokens:
            self._smart_truncate()

    def get_messages(self, include_summaries: bool = True) -> List[Dict[str, Any]]:
        """
        Get conversation messages in chronological order.

        Args:
            include_summaries: Whether to include summaries at the beginning

        Returns:
            List of messages and summaries in dict format
        """
        result = []

        # Add summaries first if requested
        if include_summaries:
            for summary in self.summaries:
                result.append({
                    "role": "system",
                    "content": f"[Previous conversation summary: {summary.summary_content}]",
                    "timestamp": summary.created_at.isoformat(),
                    "metadata": {
                        "type": "summary",
                        "summary_id": summary.summary_id,
                        "message_count": summary.message_count,
                        **summary.metadata
                    }
                })

        # Add current messages
        for message in self.messages:
            result.append(message.to_dict())

        return result

    def get_recent_messages(self, count: int) -> List[Dict[str, Any]]:
        """Get the most recent messages."""
        recent_messages = list(self.messages)[-count:] if count > 0 else list(self.messages)
        return [msg.to_dict() for msg in recent_messages]

    def _smart_truncate(self) -> None:
        """Smart truncation that preserves important messages and creates summaries."""
        if len(self.messages) <= self.max_messages and self.total_tokens <= self.max_tokens:
            return

        # Separate messages by priority
        critical_messages = []
        high_priority = []
        medium_priority = []
        low_priority = []

        for message in self.messages:
            if message.priority == MessagePriority.CRITICAL:
                critical_messages.append(message)
            elif message.priority == MessagePriority.HIGH:
                high_priority.append(message)
            elif message.priority == MessagePriority.MEDIUM:
                medium_priority.append(message)
            else:
                low_priority.append(message)

        # Always keep critical messages
        preserved_messages = critical_messages.copy()
        preserved_tokens = sum(msg.token_count for msg in preserved_messages)

        # Keep recent messages (last 10-20% regardless of priority)
        recent_count = max(5, len(self.messages) // 5)
        recent_messages = list(self.messages)[-recent_count:]

        for msg in recent_messages:
            if msg not in preserved_messages:
                preserved_messages.append(msg)
                preserved_tokens += msg.token_count

        # Add high priority messages if space allows
        for msg in reversed(high_priority):
            if (len(preserved_messages) < self.max_messages * 0.8 and
                preserved_tokens + msg.token_count < self.max_tokens * 0.8 and
                msg not in preserved_messages):
                preserved_messages.insert(-recent_count, msg)
                preserved_tokens += msg.token_count

        # Add medium priority messages if space allows
        for msg in reversed(medium_priority):
            if (len(preserved_messages) < self.max_messages * 0.9 and
                preserved_tokens + msg.token_count < self.max_tokens * 0.9 and
                msg not in preserved_messages):
                preserved_messages.insert(-recent_count, msg)
                preserved_tokens += msg.token_count

        # Create summary of removed messages
        removed_messages = [msg for msg in self.messages if msg not in preserved_messages]
        if removed_messages:
            summary = self._create_summary(removed_messages)
            self.summaries.append(summary)

        # Update message list and token count
        self.messages = deque(sorted(preserved_messages, key=lambda x: x.timestamp),
                             maxlen=self.max_messages * 2)
        self.total_tokens = preserved_tokens

    def _create_summary(self, messages: List[ConversationMessage]) -> ConversationSummary:
        """Create a summary of removed messages."""
        if not messages:
            return None

        # Sort messages by timestamp
        sorted_messages = sorted(messages, key=lambda x: x.timestamp)

        # Create simple summary (in a real implementation, this could use LLM)
        summary_parts = []
        user_messages = [msg for msg in sorted_messages if msg.role == MessageRole.USER]
        assistant_messages = [msg for msg in sorted_messages if msg.role == MessageRole.ASSISTANT]

        if user_messages:
            summary_parts.append(f"User discussed: {len(user_messages)} topics")
        if assistant_messages:
            summary_parts.append(f"Assistant provided {len(assistant_messages)} responses")

        # Add key topics (simple keyword extraction)
        key_words = self._extract_key_words([msg.content for msg in sorted_messages])
        if key_words:
            summary_parts.append(f"Key topics: {', '.join(key_words[:5])}")

        summary_content = "; ".join(summary_parts)

        return ConversationSummary(
            summary_id=str(uuid.uuid4()),
            session_id=self.session_id,
            tenant_id=self.tenant_id,
            summary_content=summary_content,
            message_count=len(messages),
            start_time=sorted_messages[0].timestamp,
            end_time=sorted_messages[-1].timestamp,
            created_at=datetime.now(timezone.utc),
            token_count=sum(msg.token_count for msg in messages)
        )

    def _extract_key_words(self, texts: List[str]) -> List[str]:
        """Simple keyword extraction from text content."""
        # Simple implementation - in practice, could use NLP libraries
        word_freq = defaultdict(int)
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can', 'cannot', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them'}

        for text in texts:
            words = text.lower().split()
            for word in words:
                # Remove punctuation and filter short words
                clean_word = ''.join(c for c in word if c.isalnum())
                if len(clean_word) > 3 and clean_word not in stop_words:
                    word_freq[clean_word] += 1

        # Return most frequent words
        return [word for word, freq in sorted(word_freq.items(), key=lambda x: x[1], reverse=True)]

    def clear(self) -> None:
        """Clear all messages and summaries."""
        self.messages.clear()
        self.summaries.clear()
        self.total_tokens = 0

    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about this conversation."""
        return {
            "session_id": self.session_id,
            "tenant_id": self.tenant_id,
            "message_count": len(self.messages),
            "summary_count": len(self.summaries),
            "total_tokens": self.total_tokens,
            "created_at": self.created_at.isoformat(),
            "last_activity": self.last_activity.isoformat(),
            "max_messages": self.max_messages,
            "max_tokens": self.max_tokens
        }


class HistoryManager:
    """
    Manager for multiple conversation histories with tenant isolation.

    Manages conversation sessions across multiple tenants with automatic
    cleanup and session management.
    """

    def __init__(
        self,
        max_messages: int = 50,
        max_tokens: int = 4000,
        max_sessions_per_tenant: int = 100,
        session_timeout_hours: int = 24
    ):
        """
        Initialize the history manager.

        Args:
            max_messages: Maximum messages per session
            max_tokens: Maximum tokens per session
            max_sessions_per_tenant: Maximum sessions per tenant
            session_timeout_hours: Hours after which inactive sessions expire
        """
        self.max_messages = max_messages
        self.max_tokens = max_tokens
        self.max_sessions_per_tenant = max_sessions_per_tenant
        self.session_timeout_hours = session_timeout_hours

        # Storage for conversation histories
        self.conversations: Dict[str, ConversationHistory] = {}

        # Tenant -> Session mapping
        self.tenant_sessions: Dict[str, List[str]] = defaultdict(list)

    def _get_session_key(self, tenant_id: str, session_id: str) -> str:
        """Get internal key for session lookup."""
        return f"{tenant_id}:{session_id}"

    def get_or_create_session(self, tenant_id: str, session_id: str) -> ConversationHistory:
        """Get existing session or create new one."""
        session_key = self._get_session_key(tenant_id, session_id)

        if session_key not in self.conversations:
            # Create new conversation history
            conversation = ConversationHistory(
                session_id=session_id,
                tenant_id=tenant_id,
                max_messages=self.max_messages,
                max_tokens=self.max_tokens
            )
            self.conversations[session_key] = conversation
            self.tenant_sessions[tenant_id].append(session_id)

            # Clean up old sessions if needed
            self._cleanup_tenant_sessions(tenant_id)

        return self.conversations[session_key]

    def add_message(
        self,
        tenant_id: str,
        session_id: str,
        message: Dict[str, Any],
        priority: MessagePriority = MessagePriority.MEDIUM
    ) -> None:
        """
        Add a message to a conversation session.

        Args:
            tenant_id: Tenant identifier
            session_id: Session identifier
            message: Message dictionary
            priority: Message priority for retention
        """
        conversation = self.get_or_create_session(tenant_id, session_id)

        # Convert dict to ConversationMessage
        conv_message = ConversationMessage(
            message_id=message.get("message_id", str(uuid.uuid4())),
            role=MessageRole(message["role"]),
            content=message["content"],
            timestamp=datetime.fromisoformat(message["timestamp"]) if "timestamp" in message
                     else datetime.now(timezone.utc),
            session_id=session_id,
            tenant_id=tenant_id,
            metadata=message.get("metadata", {}),
            token_count=message.get("token_count", len(message["content"]) // 4),  # Rough estimate
            priority=priority,
            context_id=message.get("context_id"),
            run_id=message.get("run_id")
        )

        conversation.add_message(conv_message)

    def get_history(
        self,
        tenant_id: str,
        session_id: str,
        include_summaries: bool = True
    ) -> List[Dict[str, Any]]:
        """Get conversation history for a session."""
        session_key = self._get_session_key(tenant_id, session_id)

        if session_key not in self.conversations:
            return []

        return self.conversations[session_key].get_messages(include_summaries)

    def get_recent_messages(
        self,
        tenant_id: str,
        session_id: str,
        count: int = 10
    ) -> List[Dict[str, Any]]:
        """Get recent messages from a session."""
        session_key = self._get_session_key(tenant_id, session_id)

        if session_key not in self.conversations:
            return []

        return self.conversations[session_key].get_recent_messages(count)

    def clear_session(self, tenant_id: str, session_id: str) -> None:
        """Clear a specific session."""
        session_key = self._get_session_key(tenant_id, session_id)

        if session_key in self.conversations:
            del self.conversations[session_key]

        if session_id in self.tenant_sessions[tenant_id]:
            self.tenant_sessions[tenant_id].remove(session_id)

    def clear_tenant_sessions(self, tenant_id: str) -> None:
        """Clear all sessions for a tenant."""
        session_ids = self.tenant_sessions[tenant_id].copy()

        for session_id in session_ids:
            self.clear_session(tenant_id, session_id)

        self.tenant_sessions[tenant_id].clear()

    def get_session_info(self, tenant_id: str, session_id: str) -> Dict[str, Any]:
        """Get information about a session."""
        session_key = self._get_session_key(tenant_id, session_id)

        if session_key not in self.conversations:
            return {}

        conversation = self.conversations[session_key]
        return conversation.get_stats()

    def get_tenant_sessions(self, tenant_id: str) -> List[Dict[str, Any]]:
        """Get all sessions for a tenant."""
        sessions = []

        for session_id in self.tenant_sessions[tenant_id]:
            session_info = self.get_session_info(tenant_id, session_id)
            if session_info:
                sessions.append(session_info)

        return sessions

    def _cleanup_tenant_sessions(self, tenant_id: str) -> None:
        """Clean up old sessions for a tenant."""
        sessions = self.tenant_sessions[tenant_id]

        if len(sessions) <= self.max_sessions_per_tenant:
            return

        # Get session info with last activity
        session_info = []
        for session_id in sessions:
            session_key = self._get_session_key(tenant_id, session_id)
            if session_key in self.conversations:
                conv = self.conversations[session_key]
                session_info.append((session_id, conv.last_activity))

        # Sort by last activity (oldest first)
        session_info.sort(key=lambda x: x[1])

        # Remove oldest sessions
        sessions_to_remove = len(sessions) - self.max_sessions_per_tenant
        for i in range(sessions_to_remove):
            session_id = session_info[i][0]
            self.clear_session(tenant_id, session_id)

    def get_global_stats(self) -> Dict[str, Any]:
        """Get global statistics across all sessions."""
        total_sessions = len(self.conversations)
        total_messages = sum(len(conv.messages) for conv in self.conversations.values())
        total_summaries = sum(len(conv.summaries) for conv in self.conversations.values())
        total_tokens = sum(conv.total_tokens for conv in self.conversations.values())

        tenant_stats = {}
        for tenant_id, session_ids in self.tenant_sessions.items():
            tenant_stats[tenant_id] = {
                "session_count": len(session_ids),
                "message_count": sum(
                    len(self.conversations[self._get_session_key(tenant_id, sid)].messages)
                    for sid in session_ids
                    if self._get_session_key(tenant_id, sid) in self.conversations
                )
            }

        return {
            "total_sessions": total_sessions,
            "total_messages": total_messages,
            "total_summaries": total_summaries,
            "total_tokens": total_tokens,
            "tenant_count": len(self.tenant_sessions),
            "tenant_stats": tenant_stats,
            "max_sessions_per_tenant": self.max_sessions_per_tenant,
            "max_messages_per_session": self.max_messages,
            "max_tokens_per_session": self.max_tokens
        }