#!/usr/bin/env python3
"""
Debug script to see the exact result structure from LangGraph.
"""

import uuid
from shared import ContextManager
from shared.context_manager.adapters.langgraph import LangGraphAdapter
from shared.utils.config import load_config
from main import create_enhanced_graph, setup_sample_documents

def debug_result_structure():
    """Debug the exact result structure from LangGraph execution."""
    print("=" * 60)
    print("RESULT STRUCTURE DEBUG")
    print("=" * 60)

    # Initialize
    config = load_config()
    context_manager = ContextManager()

    # Setup documents
    tenant_id = config.tenant_id
    setup_sample_documents(context_manager, tenant_id)

    # Initialize LangGraph adapter
    adapter = LangGraphAdapter(context_manager)

    # Create enhanced graph
    graph = create_enhanced_graph(context_manager)

    # Test query
    query = "What's the weather like in San Francisco?"
    session_id = str(uuid.uuid4())

    print(f"Query: {query}")
    print("-" * 60)

    try:
        # Create enhanced state
        state = adapter.create_enhanced_state(
            initial_message=query,
            tenant_id=tenant_id,
            session_id=session_id
        )

        print("INPUT STATE KEYS:")
        for key, value in state.items():
            print(f"  {key}: {type(value)} = {str(value)[:100]}...")

        print("\nEXECUTING GRAPH...")

        # Execute graph
        result = graph.invoke(state)

        print("\nRESULT KEYS:")
        for key, value in result.items():
            print(f"  {key}: {type(value)} = {str(value)[:100]}...")

        print(f"\nSTRUCTURED_RESPONSE:")
        structured_response = result.get("structured_response")
        print(f"  Type: {type(structured_response)}")
        print(f"  Value: {structured_response}")
        print(f"  Is None: {structured_response is None}")

        if structured_response:
            print(f"  Attributes:")
            for attr in dir(structured_response):
                if not attr.startswith('_'):
                    try:
                        val = getattr(structured_response, attr)
                        print(f"    {attr}: {val}")
                    except:
                        print(f"    {attr}: <error accessing>")

        print(f"\nFULL RESULT OBJECT:")
        import json
        try:
            # Try to serialize the result to see all data
            print(json.dumps(result, default=str, indent=2)[:2000] + "...")
        except Exception as e:
            print(f"Cannot serialize: {e}")
            print(f"Raw result: {result}")

    except Exception as e:
        print(f"Error during execution: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_result_structure()