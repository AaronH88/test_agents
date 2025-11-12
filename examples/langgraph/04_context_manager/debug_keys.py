#!/usr/bin/env python3
"""
Debug script to see exact keys in the result.
"""

import uuid
import json
from shared import ContextManager
from shared.context_manager.adapters.langgraph import LangGraphAdapter
from shared.utils.config import load_config
from main import create_enhanced_graph, setup_sample_documents

def debug_keys():
    """Debug the exact keys in the result."""
    print("=" * 60)
    print("KEYS DEBUG")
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

    try:
        # Create enhanced state
        state = adapter.create_enhanced_state(
            initial_message=query,
            tenant_id=tenant_id,
            session_id=session_id
        )

        # Execute graph
        result = graph.invoke(state)

        print("ALL RESULT KEYS:")
        for key in sorted(result.keys()):
            value = result[key]
            print(f"  '{key}': {type(value).__name__}")
            if key == "structured_response":
                print(f"    Value: {value}")
                print(f"    Is None: {value is None}")
                if value is not None:
                    print(f"    Type: {type(value)}")
                    print(f"    Attributes: {[attr for attr in dir(value) if not attr.startswith('_')]}")

        # Look specifically for anything that might contain the structured response
        print("\nSEARCHING FOR STRUCTURED RESPONSE:")
        for key, value in result.items():
            if hasattr(value, 'location') or hasattr(value, 'temperature'):
                print(f"  Found structured object in '{key}': {value}")
            if 'response' in key.lower():
                print(f"  Response-related key '{key}': {type(value)} = {value}")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_keys()