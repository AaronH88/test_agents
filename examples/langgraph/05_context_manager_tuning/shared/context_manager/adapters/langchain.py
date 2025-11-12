"""
LangChain adapter for the context manager.

Provides integration with LangChain chains and agents including
memory replacement and chain enhancement.
"""

from typing import Dict, List, Any, Optional
from abc import ABC, abstractmethod

try:
    from langchain.memory.chat_memory import BaseChatMemory
    from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
    from langchain.schema import BaseMemory
    from langchain_core.runnables import Runnable
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    BaseChatMemory = object
    BaseMessage = Any
    BaseMemory = object
    Runnable = object

from ..core import ContextManager, ContextPackage


class ContextualMemory(BaseChatMemory if LANGCHAIN_AVAILABLE else object):
    """
    Context manager-backed memory for LangChain.

    Replaces standard LangChain memory with context manager functionality
    providing enhanced conversation history and retrieval capabilities.
    """

    def __init__(
        self,
        context_manager: ContextManager,
        tenant_id: str = "default",
        session_id: Optional[str] = None,
        return_messages: bool = True,
        **kwargs
    ):
        """
        Initialize contextual memory.

        Args:
            context_manager: Context manager instance
            tenant_id: Tenant identifier
            session_id: Session identifier
            return_messages: Whether to return messages or string format
            **kwargs: Additional memory parameters
        """
        if LANGCHAIN_AVAILABLE:
            super().__init__(return_messages=return_messages, **kwargs)

        self.context_manager = context_manager
        self.tenant_id = tenant_id
        self.session_id = session_id or "default_session"
        self.return_messages = return_messages

    @property
    def memory_variables(self) -> List[str]:
        """Return memory variables."""
        return ["history", "context"]

    def load_memory_variables(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Load memory variables from context manager."""
        # Get conversation history
        history = self.context_manager.history_manager.get_history(
            tenant_id=self.tenant_id,
            session_id=self.session_id
        )

        if self.return_messages and LANGCHAIN_AVAILABLE:
            # Convert to LangChain message format
            messages = []
            for msg in history:
                if msg["role"] == "user":
                    messages.append(HumanMessage(content=msg["content"]))
                elif msg["role"] == "assistant":
                    messages.append(AIMessage(content=msg["content"]))

            return {"history": messages, "context": history}
        else:
            # Return as string format
            history_str = "\n".join([
                f"{msg['role']}: {msg['content']}" for msg in history
            ])
            return {"history": history_str, "context": history}

    def save_context(self, inputs: Dict[str, Any], outputs: Dict[str, str]) -> None:
        """Save context to context manager."""
        # Extract input message
        if "input" in inputs:
            user_message = {
                "role": "user",
                "content": inputs["input"],
                "timestamp": self.context_manager.observability.create_correlation_id()
            }
            self.context_manager.history_manager.add_message(
                tenant_id=self.tenant_id,
                session_id=self.session_id,
                message=user_message
            )

        # Extract output message
        if "output" in outputs:
            assistant_message = {
                "role": "assistant",
                "content": outputs["output"],
                "timestamp": self.context_manager.observability.create_correlation_id()
            }
            self.context_manager.history_manager.add_message(
                tenant_id=self.tenant_id,
                session_id=self.session_id,
                message=assistant_message
            )

    def clear(self) -> None:
        """Clear conversation history."""
        self.context_manager.history_manager.clear_session(
            tenant_id=self.tenant_id,
            session_id=self.session_id
        )


class ContextualChain:
    """
    Wrapper for LangChain chains with context management.

    Enhances existing chains with retrieval, conversation history,
    and observability features.
    """

    def __init__(
        self,
        chain: Runnable,
        context_manager: ContextManager,
        tenant_id: str = "default",
        enable_retrieval: bool = True,
        enable_history: bool = True
    ):
        """
        Initialize contextual chain.

        Args:
            chain: Original LangChain chain
            context_manager: Context manager instance
            tenant_id: Tenant identifier
            enable_retrieval: Whether to enable document retrieval
            enable_history: Whether to enable conversation history
        """
        self.chain = chain
        self.context_manager = context_manager
        self.tenant_id = tenant_id
        self.enable_retrieval = enable_retrieval
        self.enable_history = enable_history

    def invoke(self, inputs: Dict[str, Any], session_id: Optional[str] = None, **kwargs) -> Any:
        """
        Invoke the chain with context enhancement.

        Args:
            inputs: Chain inputs
            session_id: Session identifier
            **kwargs: Additional chain parameters

        Returns:
            Chain output enhanced with context
        """
        session_id = session_id or "default_session"

        with self.context_manager.observability.trace_context(
            "contextual_chain_invoke",
            {
                "tenant_id": self.tenant_id,
                "session_id": session_id,
                "chain_type": type(self.chain).__name__
            }
        ) as trace:

            try:
                # Build context if retrieval is enabled
                if self.enable_retrieval and "input" in inputs:
                    context_package = self.context_manager.build_context(
                        query=inputs["input"],
                        tenant_id=self.tenant_id,
                        session_id=session_id
                    )

                    # Enhance inputs with retrieved documents
                    if context_package.retrieved_documents:
                        context_info = "\n".join([
                            f"Context: {doc['content'][:200]}..."
                            for doc in context_package.retrieved_documents[:3]
                        ])
                        inputs["context"] = context_info

                # Replace memory with contextual memory if needed
                if self.enable_history and hasattr(self.chain, 'memory'):
                    original_memory = self.chain.memory
                    self.chain.memory = ContextualMemory(
                        context_manager=self.context_manager,
                        tenant_id=self.tenant_id,
                        session_id=session_id
                    )

                    try:
                        result = self.chain.invoke(inputs, **kwargs)
                    finally:
                        # Restore original memory
                        self.chain.memory = original_memory
                else:
                    result = self.chain.invoke(inputs, **kwargs)

                # Log metrics
                if trace:
                    trace.set_attribute("success", True)
                    if self.enable_retrieval:
                        trace.set_attribute("retrieved_docs", len(context_package.retrieved_documents))

                return result

            except Exception as e:
                if trace:
                    trace.set_status("error", str(e))
                self.context_manager.observability.log_error(
                    f"Error in contextual chain: {str(e)}"
                )
                raise

    async def ainvoke(self, inputs: Dict[str, Any], session_id: Optional[str] = None, **kwargs) -> Any:
        """Async version of invoke."""
        # For now, just call the sync version
        # In a full implementation, this would be properly async
        return self.invoke(inputs, session_id, **kwargs)


class LangChainAdapter:
    """
    Adapter for integrating context manager with LangChain.

    Provides utilities for enhancing LangChain chains and agents
    with context management capabilities.
    """

    def __init__(self, context_manager: Optional[ContextManager] = None):
        """
        Initialize the LangChain adapter.

        Args:
            context_manager: Context manager instance
        """
        self.context_manager = context_manager or ContextManager()

    def create_contextual_memory(
        self,
        tenant_id: str = "default",
        session_id: Optional[str] = None,
        **kwargs
    ) -> ContextualMemory:
        """
        Create a contextual memory instance.

        Args:
            tenant_id: Tenant identifier
            session_id: Session identifier
            **kwargs: Additional memory parameters

        Returns:
            Contextual memory instance
        """
        return ContextualMemory(
            context_manager=self.context_manager,
            tenant_id=tenant_id,
            session_id=session_id,
            **kwargs
        )

    def enhance_chain(
        self,
        chain: Runnable,
        tenant_id: str = "default",
        enable_retrieval: bool = True,
        enable_history: bool = True
    ) -> ContextualChain:
        """
        Enhance a LangChain chain with context management.

        Args:
            chain: Original chain
            tenant_id: Tenant identifier
            enable_retrieval: Whether to enable retrieval
            enable_history: Whether to enable history

        Returns:
            Enhanced contextual chain
        """
        return ContextualChain(
            chain=chain,
            context_manager=self.context_manager,
            tenant_id=tenant_id,
            enable_retrieval=enable_retrieval,
            enable_history=enable_history
        )

    def create_rag_prompt_template(self, base_template: str) -> str:
        """
        Create a RAG-enabled prompt template.

        Args:
            base_template: Base prompt template

        Returns:
            Enhanced template with context placeholders
        """
        enhanced_template = f"""
You are an AI assistant with access to relevant context documents.

Context Documents:
{{context}}

Conversation History:
{{history}}

Current Query: {{input}}

{base_template}

Please provide a helpful response based on the context and conversation history.
"""
        return enhanced_template.strip()

    def get_memory_stats(self, tenant_id: str, session_id: str) -> Dict[str, Any]:
        """
        Get statistics about memory/history for a session.

        Args:
            tenant_id: Tenant identifier
            session_id: Session identifier

        Returns:
            Memory statistics
        """
        return self.context_manager.history_manager.get_session_info(
            tenant_id=tenant_id,
            session_id=session_id
        )

    def clear_memory(self, tenant_id: str, session_id: str) -> None:
        """
        Clear memory for a session.

        Args:
            tenant_id: Tenant identifier
            session_id: Session identifier
        """
        self.context_manager.history_manager.clear_session(
            tenant_id=tenant_id,
            session_id=session_id
        )

    def add_documents_for_retrieval(
        self,
        documents: List[str],
        tenant_id: str = "default",
        metadata: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        """
        Add documents to the retrieval system.

        Args:
            documents: List of document texts
            tenant_id: Tenant identifier
            metadata: Optional metadata for documents

        Returns:
            List of document IDs
        """
        return self.context_manager.add_documents(
            documents=documents,
            tenant_id=tenant_id,
            metadata=metadata
        )

    def health_check(self) -> Dict[str, Any]:
        """
        Get health status of the context manager.

        Returns:
            Health status information
        """
        return {
            "context_manager": True,
            "observability": self.context_manager.observability.get_health_status(),
            "providers": self.context_manager.provider_manager.health_check(),
            "history_stats": self.context_manager.history_manager.get_global_stats()
        }