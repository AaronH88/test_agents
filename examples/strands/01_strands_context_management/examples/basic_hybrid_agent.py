"""
Basic Hybrid Agent Example.

This example demonstrates how to create and use a simple Strands agent
enhanced with custom context management capabilities.
"""

import asyncio
import json
import logging
from pathlib import Path

# Import our hybrid components
from ..hybrid_agents import create_conversational_agent, ProfileAgentConfig
from ..strands_tools import (
    initialize_retrieval_tool,
    initialize_quality_tool,
    RetrievalToolConfig,
    QualityToolConfig
)
from ..shared import load_config, setup_logging

logger = logging.getLogger(__name__)


async def demo_basic_hybrid_agent():
    """
    Demonstrate basic usage of a hybrid Strands agent with custom context management.

    This example shows:
    1. Setting up the hybrid system
    2. Creating a profile-based agent
    3. Adding documents to the knowledge base
    4. Querying with advanced retrieval
    5. Quality validation of responses
    """

    print("🚀 Basic Hybrid Agent Demo")
    print("=" * 50)

    try:
        # 1. Setup and Configuration
        print("\n1. Setting up configuration...")

        config = load_config()
        setup_logging(config)

        # Initialize tool systems
        retrieval_config = RetrievalToolConfig(
            vector_store_path="./demo_vector_db",
            embedding_model="all-MiniLM-L6-v2",
            enable_fallback=True
        )

        quality_config = QualityToolConfig(
            embedding_model="all-MiniLM-L6-v2",
            enable_detailed_analysis=True
        )

        await initialize_retrieval_tool(retrieval_config)
        await initialize_quality_tool(quality_config)

        print("✅ Tools initialized successfully")

        # 2. Create Profile-Based Agent
        print("\n2. Creating conversational agent...")

        agent_config = ProfileAgentConfig(
            agent_name="demo_assistant",
            profile_name="conversational",
            tenant_id="demo_tenant",
            session_manager_type="file",
            session_storage_path="./demo_sessions"
        )

        agent = create_conversational_agent(
            agent_name="demo_assistant",
            tenant_id="demo_tenant"
        )

        print(f"✅ Created agent: {agent_config.agent_name} with profile: {agent_config.profile_name}")

        # 3. Add Sample Documents
        print("\n3. Adding sample documents to knowledge base...")

        sample_documents = [
            {
                "content": """
                Company Security Policy v2.1

                Password Requirements:
                - Minimum 12 characters
                - Must include uppercase, lowercase, numbers, and symbols
                - Cannot reuse last 6 passwords
                - Must be changed every 90 days

                Access Control:
                - All employees must use multi-factor authentication
                - VPN required for remote access
                - Regular access reviews conducted quarterly
                """,
                "metadata": {
                    "title": "Security Policy v2.1",
                    "type": "policy",
                    "department": "IT Security",
                    "last_updated": "2024-01-15"
                }
            },
            {
                "content": """
                Employee Handbook - Remote Work Guidelines

                Remote Work Eligibility:
                - All full-time employees are eligible
                - Manager approval required
                - Home office setup requirements must be met

                Communication Requirements:
                - Daily check-ins with team
                - Available during core hours (9 AM - 3 PM local time)
                - Response to messages within 4 hours

                Equipment and Support:
                - Company laptop and monitor provided
                - IT support available 24/7
                - Monthly stipend for internet and utilities
                """,
                "metadata": {
                    "title": "Remote Work Guidelines",
                    "type": "handbook",
                    "department": "HR",
                    "last_updated": "2024-02-01"
                }
            },
            {
                "content": """
                Product Launch Checklist

                Pre-Launch (30 days):
                - Finalize product specifications
                - Complete QA testing
                - Prepare marketing materials
                - Train customer support team

                Launch Day:
                - Deploy to production
                - Monitor system performance
                - Activate marketing campaigns
                - Track key metrics

                Post-Launch (7 days):
                - Collect user feedback
                - Address critical issues
                - Analyze performance data
                - Plan next iteration
                """,
                "metadata": {
                    "title": "Product Launch Checklist",
                    "type": "process",
                    "department": "Product",
                    "last_updated": "2024-01-20"
                }
            }
        ]

        # Use the advanced retrieval tool to add documents
        from ..strands_tools.retrieval_tool import add_documents_to_knowledge_base

        documents_json = json.dumps(sample_documents)
        add_result = add_documents_to_knowledge_base(
            documents=documents_json,
            tenant_id="demo_tenant",
            source="demo_data"
        )

        add_result_data = json.loads(add_result)
        if add_result_data.get("success"):
            print(f"✅ Added {add_result_data['documents_added']} documents to knowledge base")
        else:
            print(f"❌ Failed to add documents: {add_result_data.get('error')}")

        # 4. Demonstrate Queries with Advanced Retrieval
        print("\n4. Demonstrating queries with advanced retrieval...")

        sample_queries = [
            "What are the password requirements in our security policy?",
            "How do I set up remote work?",
            "What should I do on product launch day?"
        ]

        for i, query in enumerate(sample_queries, 1):
            print(f"\n--- Query {i}: {query} ---")

            # Use the advanced retrieval tool directly
            from ..strands_tools.retrieval_tool import advanced_retrieval

            retrieval_result = advanced_retrieval(
                query=query,
                profile_name="conversational",
                tenant_id="demo_tenant",
                max_results=3,
                include_quality_scores=True
            )

            retrieval_data = json.loads(retrieval_result)

            if retrieval_data.get("retrieved_documents"):
                print(f"📄 Retrieved {len(retrieval_data['retrieved_documents'])} documents")

                # Show quality metrics
                quality_metrics = retrieval_data.get("quality_metrics", {})
                if quality_metrics:
                    print(f"📊 Quality Scores:")
                    print(f"   Grounding: {quality_metrics['grounding_score']:.2f}")
                    print(f"   Relevance: {quality_metrics['relevance_score']:.2f}")
                    print(f"   Confidence: {quality_metrics['confidence_score']:.2f}")

                # Show first document snippet
                first_doc = retrieval_data['retrieved_documents'][0]
                content_snippet = first_doc['content'][:200] + "..." if len(first_doc['content']) > 200 else first_doc['content']
                print(f"📖 Top result: {content_snippet}")

            else:
                print("❌ No documents retrieved")

        # 5. Demonstrate Quality Validation
        print("\n5. Demonstrating quality validation...")

        # Create a sample response to validate
        sample_response = """
        Based on the security policy, our password requirements are:
        - Minimum 12 characters
        - Must include uppercase, lowercase, numbers, and symbols
        - Cannot reuse last 6 passwords
        - Must be changed every 90 days

        This ensures strong security for all company accounts.
        """

        sample_query = "What are the password requirements?"

        # Get documents for the query first
        retrieval_result = advanced_retrieval(
            query=sample_query,
            profile_name="conversational",
            tenant_id="demo_tenant",
            max_results=3
        )

        retrieval_data = json.loads(retrieval_result)
        retrieved_documents = json.dumps(retrieval_data.get("retrieved_documents", []))

        # Validate the response quality
        from ..strands_tools.quality_tool import validate_response_quality

        validation_result = validate_response_quality(
            response=sample_response,
            query=sample_query,
            retrieved_documents=retrieved_documents,
            profile_name="conversational",
            detailed_analysis=True
        )

        validation_data = json.loads(validation_result)

        print(f"🔍 Quality Validation Results:")
        print(f"   Valid: {validation_data['is_valid']}")

        quality_scores = validation_data.get('quality_scores', {})
        print(f"   Grounding: {quality_scores.get('grounding_score', 0):.2f}")
        print(f"   Relevance: {quality_scores.get('relevance_score', 0):.2f}")
        print(f"   Confidence: {quality_scores.get('confidence_score', 0):.2f}")

        issues = validation_data.get('quality_issues', [])
        if issues:
            print(f"   Issues: {', '.join(issues)}")
        else:
            print("   Issues: None detected")

        # 6. Summary
        print("\n6. Demo Summary")
        print("=" * 30)
        print("✅ Successfully demonstrated:")
        print("   - Hybrid agent creation with profiles")
        print("   - Document ingestion with tenant isolation")
        print("   - Advanced two-stage retrieval")
        print("   - Quality scoring and validation")
        print("   - Multi-tenant data management")

        return {
            "demo_completed": True,
            "agent_config": agent_config,
            "documents_added": len(sample_documents),
            "queries_tested": len(sample_queries),
            "quality_validation": validation_data['is_valid']
        }

    except Exception as e:
        logger.error(f"Demo failed: {e}")
        print(f"❌ Demo failed: {e}")
        return {"demo_completed": False, "error": str(e)}


def run_basic_demo():
    """Run the basic demo in a sync context."""
    return asyncio.run(demo_basic_hybrid_agent())


if __name__ == "__main__":
    # Run the demo
    result = run_basic_demo()

    if result.get("demo_completed"):
        print("\n🎉 Demo completed successfully!")
    else:
        print(f"\n💥 Demo failed: {result.get('error')}")

    print("\nNext steps:")
    print("- Try the multi-tenant demo: python -m examples.multi_tenant_demo")
    print("- Compare profiles: python -m examples.profile_comparison")
    print("- Explore quality validation: python -m examples.quality_validation_demo")