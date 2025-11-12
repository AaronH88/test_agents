#!/usr/bin/env python3
"""
Debug script to see full context manager output and prompts.
"""

import uuid
from shared import ContextManager
from shared.context_manager.adapters.langgraph import LangGraphAdapter
from shared.utils.config import load_config
from main import setup_sample_documents

def debug_context_manager():
    """Debug the context manager step by step."""
    print("=" * 60)
    print("CONTEXT MANAGER DEBUG")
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
    print(f"Tenant: {tenant_id}")
    print(f"Session: {session_id}")
    print("-" * 60)

    # Build context package
    print("BUILDING CONTEXT PACKAGE...")
    context_package = context_manager.build_context(
        query=query,
        tenant_id=tenant_id,
        session_id=session_id,
        run_id=run_id
    )

    print("\nCONTEXT PACKAGE DETAILS:")
    print(f"Context ID: {context_package.context_id}")
    print(f"Messages Count: {len(context_package.messages)}")
    print(f"Retrieved Documents: {len(context_package.retrieved_documents)}")
    print(f"Grounding Score: {context_package.grounding_score:.2f}")
    print(f"Relevance Score: {context_package.relevance_score:.2f}")
    print(f"Confidence Score: {context_package.confidence_score:.2f}")
    print(f"Token Count: {context_package.token_count}")

    # Show conversation messages
    print("\nCONVERSATION MESSAGES:")
    for i, msg in enumerate(context_package.messages):
        print(f"{i+1}. Role: {msg.get('role')}")
        print(f"   Content: {msg.get('content')[:100]}...")
        print(f"   Timestamp: {msg.get('timestamp')}")
        print()

    # Show retrieved documents
    print("RETRIEVED DOCUMENTS:")
    for i, doc in enumerate(context_package.retrieved_documents):
        print(f"{i+1}. Score: {doc.get('score', 0.0):.2f}")
        print(f"   Content: {doc['content'][:200]}...")
        print(f"   Metadata: {doc.get('metadata', {})}")
        print()

    # Format context docs as they would appear in prompt
    print("FORMATTED CONTEXT FOR PROMPT:")
    context_docs = "\n".join([
        f"- {doc['content'][:200]}..."
        for doc in context_package.retrieved_documents[:3]
    ]) if context_package.retrieved_documents else "No additional context available."

    # Format conversation summary
    recent_messages = context_package.messages[-5:]
    conversation_summary = "\n".join([
        f"{msg.get('role', 'unknown')}: {msg.get('content', '')[:100]}..."
        for msg in recent_messages[:-1]
    ]) if len(recent_messages) > 1 else "No previous conversation."

    print("\nCONTEXT DOCS (as formatted for LLM):")
    print(context_docs)
    print("\nCONVERSATION SUMMARY (as formatted for LLM):")
    print(conversation_summary)

    # Build the actual system prompt
    system_prompt = """You are a weather assistant with access to additional context information.

Retrieved Context:
{context_docs}

Conversation History:
{conversation_summary}

Provide accurate weather information in the specified structured format.
Use the context to enhance your response with relevant local information.
Include context sources and confidence scores."""

    formatted_prompt = system_prompt.format(
        context_docs=context_docs,
        conversation_summary=conversation_summary
    )

    print("\nFULL SYSTEM PROMPT (sent to LLM):")
    print("=" * 60)
    print(formatted_prompt)
    print("=" * 60)

    # Test LLM provider directly
    print("\nTESTING LLM PROVIDER...")
    try:
        llm = context_manager.provider_manager.get_llm("ollama")
        print(f"LLM Provider: {type(llm)}")
        print(f"LLM Available: {llm is not None}")

        # Test basic LLM call
        from langchain_core.messages import HumanMessage
        test_messages = [HumanMessage(content="Hello, respond with just 'OK'")]
        basic_response = llm.invoke(test_messages)
        print(f"Basic LLM Response: {basic_response.content}")

    except Exception as e:
        print(f"LLM Provider Error: {e}")

    # Test structured output
    print("\nTESTING STRUCTURED OUTPUT...")
    try:
        from models import EnhancedWeatherResponse
        structured_llm = llm.with_structured_output(EnhancedWeatherResponse)
        print(f"Structured LLM: {type(structured_llm)}")

        # Simple structured test
        simple_prompt = "Provide weather for San Francisco: 65 degrees, sunny"
        simple_response = structured_llm.invoke([HumanMessage(content=simple_prompt)])
        print(f"Simple Structured Response: {simple_response}")

    except Exception as e:
        print(f"Structured Output Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_context_manager()