#!/usr/bin/env python3
"""
Simple test to see full context manager results without Pydantic validation issues.
"""

import uuid
from shared import ContextManager
from shared.utils.config import load_config
from main import setup_sample_documents
from langchain_core.messages import HumanMessage

def simple_test():
    """Test context manager with unstructured output to see full results."""
    print("=" * 60)
    print("SIMPLE CONTEXT MANAGER TEST")
    print("=" * 60)

    # Initialize
    config = load_config()
    context_manager = ContextManager()

    # Setup documents
    tenant_id = config.tenant_id
    setup_sample_documents(context_manager, tenant_id)

    # Test query
    query = "What's the weather like in San Francisco? I'm planning a visit."
    session_id = str(uuid.uuid4())
    run_id = str(uuid.uuid4())

    print(f"Query: {query}")
    print("-" * 60)

    # Build context package
    context_package = context_manager.build_context(
        query=query,
        tenant_id=tenant_id,
        session_id=session_id,
        run_id=run_id
    )

    # Format context for prompt (same as main.py)
    context_docs = "\n".join([
        f"- {doc['content'][:200]}..."
        for doc in context_package.retrieved_documents[:3]
    ]) if context_package.retrieved_documents else "No additional context available."

    conversation_summary = "No previous conversation."

    system_prompt = """You are a weather assistant with access to additional context information.

Retrieved Context:
{context_docs}

Conversation History:
{conversation_summary}

Provide accurate weather information for San Francisco. Include:
- Current conditions
- Temperature
- Weather description
- Local insights from the context

Be specific and use the context provided."""

    formatted_prompt = system_prompt.format(
        context_docs=context_docs,
        conversation_summary=conversation_summary
    )

    print("FULL PROMPT SENT TO LLM:")
    print("=" * 60)
    print(formatted_prompt)
    print("=" * 60)

    # Get LLM and make unstructured call
    llm = context_manager.provider_manager.get_llm("ollama")
    messages = [HumanMessage(content=formatted_prompt), HumanMessage(content=query)]

    print("SENDING TO LLM...")
    response = llm.invoke(messages)

    print("LLM RESPONSE:")
    print("=" * 60)
    print(response.content)
    print("=" * 60)

    print("\nCONTEXT STATS:")
    print(f"- Documents Retrieved: {len(context_package.retrieved_documents)}")
    print(f"- Confidence Score: {context_package.confidence_score:.2f}")
    print(f"- Token Count: {context_package.token_count}")
    print(f"- Context ID: {context_package.context_id}")

    print("\nRETRIEVED DOCUMENTS SUMMARY:")
    for i, doc in enumerate(context_package.retrieved_documents[:3], 1):
        print(f"{i}. Score: {doc.get('score', 0.0):.2f}")
        print(f"   Source: {doc.get('metadata', {}).get('source', 'Unknown')}")
        print(f"   Content: {doc['content'][:100]}...")
        print()

if __name__ == "__main__":
    simple_test()