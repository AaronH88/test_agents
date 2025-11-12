#!/usr/bin/env python3
"""
Simple test script to check weather node functionality.
"""

import uuid
from shared import ContextManager
from shared.context_manager.adapters.langgraph import LangGraphAdapter
from shared.utils.config import load_config
from main import create_enhanced_graph, setup_sample_documents

def test_weather_only():
    """Test only the weather functionality."""
    print("Testing Weather Node Only")
    print("=" * 40)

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

    # Test weather query
    query = "What's the weather like in San Francisco?"
    session_id = str(uuid.uuid4())

    print(f"Query: {query}")
    print("-" * 40)

    try:
        # Create enhanced state
        state = adapter.create_enhanced_state(
            initial_message=query,
            tenant_id=tenant_id,
            session_id=session_id
        )

        # Execute graph
        result = graph.invoke(state)

        print("RESULT KEYS:")
        for key, value in result.items():
            if key == "structured_response":
                print(f"  {key}: {type(value)} = {value}")
                if value:
                    print(f"    Location: {getattr(value, 'location', 'N/A')}")
                    print(f"    Temperature: {getattr(value, 'temperature', 'N/A')}")
                    print(f"    Condition: {getattr(value, 'condition', 'N/A')}")
            else:
                print(f"  {key}: {type(value)}")

        if result.get("structured_response"):
            print("\nSUCCESS: Structured response generated!")
            response = result["structured_response"]
            print(f"Location: {response.location}")
            print(f"Temperature: {response.temperature}°F")
            print(f"Condition: {response.condition}")
        else:
            print("\nFAILED: No structured response")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_weather_only()