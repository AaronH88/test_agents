#!/usr/bin/env python3
"""
Clean demo script focusing on context, prompts, and LLM interactions.

This script demonstrates:
1. Context retrieval and building
2. Prompt enhancement with context
3. LLM interaction with structured output
4. Clear separation between input, context, and output
"""

import os
# Disable tokenizer parallelism warning
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import uuid
import json
from shared import ContextManager
from shared.context_manager.adapters.langgraph import LangGraphAdapter
from shared.utils.config import load_config
from main import create_enhanced_graph, setup_sample_documents

def print_separator(title, char="=", width=80):
    """Print a formatted section separator."""
    padding = (width - len(title) - 2) // 2
    print(f"{char * padding} {title} {char * padding}")

def print_subsection(title, char="-", width=60):
    """Print a formatted subsection separator."""
    print(f"\n{char * 5} {title} {char * (width - len(title) - 7)}")

def clean_demo():
    """Run a clean demo focusing on context and prompts."""
    print_separator("CONTEXT MANAGER DEMO")

    # Initialize
    print("Initializing context manager...")
    config = load_config()
    context_manager = ContextManager()

    # Setup documents
    tenant_id = config.tenant_id
    print("Setting up sample documents...")
    doc_ids = setup_sample_documents(context_manager, tenant_id)
    print(f"✓ Added {len(doc_ids)} sample documents")

    # Initialize LangGraph adapter
    adapter = LangGraphAdapter(context_manager)
    graph = create_enhanced_graph(context_manager)

    # Demo query
    query = "What's the weather like in San Francisco? I'm planning a visit."
    session_id = str(uuid.uuid4())

    print_separator("QUERY PROCESSING")
    print(f"User Query: \"{query}\"")

    try:
        # Step 1: Build context
        print_subsection("1. CONTEXT RETRIEVAL")
        context_package = context_manager.build_context(
            query=query,
            tenant_id=tenant_id,
            session_id=session_id,
            run_id=str(uuid.uuid4())
        )

        print(f"Context ID: {context_package.context_id}")
        print(f"Confidence Score: {context_package.confidence_score:.2f}")
        print(f"Retrieved Documents: {len(context_package.retrieved_documents)}")

        print("\nRetrieved Context Documents:")
        for i, doc in enumerate(context_package.retrieved_documents[:3], 1):
            print(f"  {i}. Score: {doc.get('score', 0):.2f}")
            print(f"     Content: {doc['content'][:120]}...")
            print(f"     Source: {doc.get('metadata', {}).get('source', 'unknown')}")

        # Step 2: Show enhanced prompt
        print_subsection("2. PROMPT ENHANCEMENT")

        # Format context documents
        context_docs = "\\n".join([
            f"- {doc['content'][:200]}..."
            for doc in context_package.retrieved_documents[:3]
        ]) if context_package.retrieved_documents else "No additional context available."

        # Create conversation summary
        recent_messages = context_package.messages[-5:]
        conversation_summary = "\\n".join([
            f"{msg.get('role', 'unknown')}: {msg.get('content', '')[:100]}..."
            for msg in recent_messages[:-1]
        ]) if len(recent_messages) > 1 else "No previous conversation."

        # Build enhanced system prompt
        system_prompt = f"""You are a weather assistant with access to additional context information.

Retrieved Context:
{context_docs}

Conversation History:
{conversation_summary}

Provide accurate weather information in the specified structured format.
Use the context to enhance your response with relevant local information.
Include context sources and confidence scores."""

        print("Enhanced System Prompt:")
        print(f"\"\"\"{system_prompt}\"\"\"")

        print(f"\nUser Message: \"{query}\"")

        # Step 3: Create enhanced state and execute
        print_subsection("3. LLM EXECUTION")

        state = adapter.create_enhanced_state(
            initial_message=query,
            tenant_id=tenant_id,
            session_id=session_id
        )

        print("Executing LangGraph with enhanced context...")
        result = graph.invoke(state)

        # Step 4: Show results
        print_subsection("4. STRUCTURED OUTPUT")

        response = result.get("structured_response")
        if response:
            print("✓ Successfully generated structured response:")
            print(f"  Location: {response.location}")
            print(f"  Temperature: {response.temperature}°F")
            print(f"  Condition: {response.condition.value}")
            print(f"  Humidity: {response.humidity}%")
            print(f"  Description: {response.description}")

            # Context enhancement details
            if hasattr(response, 'context_metadata') and response.context_metadata:
                print(f"\n  Context Enhancement:")
                print(f"    Documents Used: {response.context_metadata.retrieved_documents_count}")
                print(f"    Provider: {response.context_metadata.provider}")
                print(f"    Model: {response.context_metadata.model}")
                print(f"    Token Count: {response.context_metadata.token_count}")

            # Local insights
            if hasattr(response, 'local_insights') and response.local_insights:
                print(f"\n  Local Insights:")
                for insight in response.local_insights:
                    print(f"    • {insight}")
        else:
            print("❌ No structured response generated")

        # Step 5: Context quality metrics
        print_subsection("5. CONTEXT QUALITY METRICS")
        print(f"Grounding Score: {context_package.grounding_score:.2f}")
        print(f"Relevance Score: {context_package.relevance_score:.2f}")
        print(f"Confidence Score: {context_package.confidence_score:.2f}")
        print(f"Total Tokens: {context_package.token_count}")

    except Exception as e:
        print(f"❌ Error during execution: {e}")
        import traceback
        traceback.print_exc()

    print_separator("DEMO COMPLETE")

if __name__ == "__main__":
    clean_demo()