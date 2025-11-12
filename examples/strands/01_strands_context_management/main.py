"""
Main Demo Script for AWS Strands + Custom Context Management Integration.

This script provides an interactive demonstration of the hybrid system
that combines Strands orchestration with advanced context management.
"""

import asyncio
import json
import logging
from pathlib import Path
import sys

# Add the current directory to Python path for imports
sys.path.insert(0, str(Path(__file__).parent))

from shared import load_config, setup_logging
from strands_tools import (
    initialize_retrieval_tool,
    initialize_quality_tool,
    RetrievalToolConfig,
    QualityToolConfig,
    advanced_retrieval,
    validate_response_quality,
    configure_profile,
    create_tenant_session
)
from hybrid_agents import (
    create_conversational_agent,
    create_knowledge_heavy_agent,
    create_precision_critical_agent,
    create_creative_agent,
    ProfileAgentConfig
)

logger = logging.getLogger(__name__)


class InteractiveDemo:
    """Interactive demonstration of the hybrid Strands + Context Management system."""

    def __init__(self):
        self.config = None
        self.current_agent = None
        self.current_profile = "conversational"
        self.tenant_id = "demo_user"
        self.session_id = None
        self.setup_complete = False

    async def run(self):
        """Run the interactive demo."""

        print("🌟 AWS Strands + Custom Context Management Demo")
        print("=" * 60)
        print("This demo showcases the hybrid system that combines:")
        print("- AWS Strands agent orchestration")
        print("- Advanced two-stage retrieval")
        print("- Quality scoring and validation")
        print("- Multi-tenant data isolation")
        print("- Profile-based behavior optimization")
        print("=" * 60)

        try:
            # Setup
            await self.setup()

            # Main interaction loop
            await self.main_loop()

        except KeyboardInterrupt:
            print("\n\n👋 Demo interrupted by user. Goodbye!")
        except Exception as e:
            logger.error(f"Demo failed: {e}")
            print(f"\n💥 Demo failed: {e}")

    async def setup(self):
        """Setup the demo environment."""

        print("\n🔧 Setting up demo environment...")

        # Load configuration
        self.config = load_config()
        setup_logging(self.config)

        # Initialize retrieval system
        retrieval_config = RetrievalToolConfig(
            vector_store_path="./demo_vector_db",
            embedding_model="all-MiniLM-L6-v2",
            enable_fallback=True
        )
        await initialize_retrieval_tool(retrieval_config)

        # Initialize quality system
        quality_config = QualityToolConfig(
            embedding_model="all-MiniLM-L6-v2",
            enable_detailed_analysis=True
        )
        await initialize_quality_tool(quality_config)

        # Create initial agent
        self.current_agent = create_conversational_agent(
            agent_name="demo_assistant",
            tenant_id=self.tenant_id
        )

        # Create session
        session_result = create_tenant_session(
            tenant_id=self.tenant_id,
            user_id="demo_user",
            session_metadata=json.dumps({"demo": True, "purpose": "interactive_demo"})
        )

        session_data = json.loads(session_result)
        self.session_id = session_data.get("session_id")

        # Add sample documents
        await self.add_sample_documents()

        self.setup_complete = True
        print("✅ Setup complete!")

    async def add_sample_documents(self):
        """Add sample documents for demonstration."""

        print("📚 Adding sample documents...")

        from strands_tools.retrieval_tool import add_documents_to_knowledge_base

        sample_docs = [
            {
                "content": """
                AI Agent Development Best Practices

                Architecture Design:
                - Use modular component design for maintainability
                - Implement proper error handling and fallback mechanisms
                - Design for scalability from the start
                - Separate concerns: retrieval, generation, and validation

                Context Management:
                - Implement intelligent context selection
                - Use quality scoring to ensure relevance
                - Support multi-tenant data isolation
                - Optimize for different use cases with profiles

                Quality Assurance:
                - Validate responses before delivery
                - Implement confidence scoring
                - Monitor performance metrics
                - Provide transparency in decision making
                """,
                "metadata": {
                    "title": "AI Agent Best Practices",
                    "type": "technical_guide",
                    "category": "development"
                }
            },
            {
                "content": """
                Customer Support Guidelines

                Response Standards:
                - Acknowledge customer within 1 hour
                - Provide clear, actionable solutions
                - Use friendly, professional tone
                - Follow up to ensure resolution

                Escalation Process:
                - Technical issues → Engineering team
                - Billing questions → Finance team
                - Policy questions → Management
                - Complaints → Customer success manager

                Tools and Resources:
                - Knowledge base for common issues
                - Ticketing system for tracking
                - Customer history for context
                - Manager approval for refunds > $100
                """,
                "metadata": {
                    "title": "Customer Support Guidelines",
                    "type": "process",
                    "category": "support"
                }
            },
            {
                "content": """
                Product Roadmap Q1 2024

                New Features:
                - Advanced analytics dashboard
                - Real-time collaboration tools
                - Mobile app enhancements
                - API rate limiting improvements

                Performance Improvements:
                - Database query optimization
                - CDN implementation
                - Caching layer enhancements
                - Load balancer configuration

                Security Updates:
                - Multi-factor authentication
                - Data encryption at rest
                - Security audit compliance
                - Penetration testing results
                """,
                "metadata": {
                    "title": "Product Roadmap Q1 2024",
                    "type": "roadmap",
                    "category": "product"
                }
            }
        ]

        documents_json = json.dumps(sample_docs)
        result = add_documents_to_knowledge_base(
            documents=documents_json,
            tenant_id=self.tenant_id,
            source="demo_data"
        )

        result_data = json.loads(result)
        if result_data.get("success"):
            print(f"✅ Added {result_data['documents_added']} documents")
        else:
            print(f"❌ Failed to add documents: {result_data.get('error')}")

    async def main_loop(self):
        """Main interaction loop."""

        if not self.setup_complete:
            print("❌ Setup not complete. Cannot start main loop.")
            return

        print(f"\n🤖 Demo Assistant ready! (Profile: {self.current_profile})")
        print("Commands:")
        print("  'help' - Show available commands")
        print("  'profile <name>' - Switch to different profile")
        print("  'quality <text>' - Validate response quality")
        print("  'stats' - Show system statistics")
        print("  'quit' - Exit demo")
        print("\nOr just ask a question!\n")

        while True:
            try:
                user_input = input(f"[{self.current_profile}] > ").strip()

                if not user_input:
                    continue

                if user_input.lower() == 'quit':
                    print("👋 Goodbye!")
                    break

                elif user_input.lower() == 'help':
                    await self.show_help()

                elif user_input.lower().startswith('profile '):
                    profile_name = user_input[8:].strip()
                    await self.switch_profile(profile_name)

                elif user_input.lower().startswith('quality '):
                    text = user_input[8:].strip()
                    await self.validate_quality(text)

                elif user_input.lower() == 'stats':
                    await self.show_stats()

                else:
                    # Regular query
                    await self.handle_query(user_input)

            except EOFError:
                print("\n👋 Goodbye!")
                break

    async def show_help(self):
        """Show help information."""

        print("\n📋 Available Commands:")
        print("=" * 30)
        print("help                     - Show this help")
        print("profile <name>          - Switch profile (conversational, knowledge_heavy, precision_critical, creative)")
        print("quality <text>          - Validate quality of text")
        print("stats                   - Show system statistics")
        print("quit                    - Exit demo")
        print("\n🔍 Available Profiles:")
        print("conversational          - Natural, engaging conversations")
        print("knowledge_heavy         - Comprehensive research and analysis")
        print("precision_critical      - High-accuracy, verification-focused")
        print("creative               - Innovative thinking and content creation")
        print("\n💬 Example queries:")
        print("'What are the best practices for AI agent development?'")
        print("'How should I handle customer support escalations?'")
        print("'What's on the product roadmap for Q1?'")

    async def switch_profile(self, profile_name: str):
        """Switch to a different profile."""

        valid_profiles = ["conversational", "knowledge_heavy", "precision_critical", "creative"]

        if profile_name not in valid_profiles:
            print(f"❌ Invalid profile. Choose from: {', '.join(valid_profiles)}")
            return

        print(f"🔄 Switching to {profile_name} profile...")

        # Configure the profile
        profile_result = configure_profile(profile_name)
        profile_data = json.loads(profile_result)

        if "error" in profile_data:
            print(f"❌ Failed to configure profile: {profile_data['error']}")
            return

        # Create new agent with the profile
        if profile_name == "conversational":
            self.current_agent = create_conversational_agent(
                agent_name="demo_assistant",
                tenant_id=self.tenant_id
            )
        elif profile_name == "knowledge_heavy":
            self.current_agent = create_knowledge_heavy_agent(
                agent_name="demo_assistant",
                tenant_id=self.tenant_id
            )
        elif profile_name == "precision_critical":
            self.current_agent = create_precision_critical_agent(
                agent_name="demo_assistant",
                tenant_id=self.tenant_id
            )
        elif profile_name == "creative":
            self.current_agent = create_creative_agent(
                agent_name="demo_assistant",
                tenant_id=self.tenant_id
            )

        self.current_profile = profile_name

        print(f"✅ Switched to {profile_name} profile")
        print(f"📝 Description: {profile_data['description']}")

        # Show key settings
        settings = profile_data.get('settings', {})
        generation = settings.get('generation', {})
        print(f"🎛️  Key settings:")
        print(f"   Temperature: {generation.get('temperature', 'N/A')}")
        print(f"   Max results: {settings.get('retrieval', {}).get('max_results', 'N/A')}")
        print(f"   Quality min: {settings.get('quality_requirements', {}).get('confidence_minimum', 'N/A')}")

    async def handle_query(self, query: str):
        """Handle a user query with retrieval and response."""

        print(f"\n🔍 Processing query: {query}")

        # Perform retrieval
        retrieval_result = advanced_retrieval(
            query=query,
            profile_name=self.current_profile,
            tenant_id=self.tenant_id,
            include_quality_scores=True
        )

        retrieval_data = json.loads(retrieval_result)

        # Show retrieval results
        documents = retrieval_data.get("retrieved_documents", [])
        quality_metrics = retrieval_data.get("quality_metrics", {})

        if documents:
            print(f"📄 Retrieved {len(documents)} documents")
            print(f"📊 Quality: Confidence {quality_metrics.get('confidence_score', 0):.2f}, "
                  f"Grounding {quality_metrics.get('grounding_score', 0):.2f}")

            # Show top document
            top_doc = documents[0]
            content_snippet = top_doc['content'][:150] + "..." if len(top_doc['content']) > 150 else top_doc['content']
            print(f"📖 Top result: {content_snippet}")

            # Generate response based on profile
            response = self.generate_profile_response(query, documents, quality_metrics)
            print(f"\n🤖 Response:\n{response}")

            # Validate response quality
            if quality_metrics.get('confidence_score', 0) >= 0.6:
                print("✅ Response meets quality standards")
            else:
                print("⚠️  Response below confidence threshold")

        else:
            print("❌ No relevant documents found")
            print("🤖 Response: I don't have specific information about that topic in my knowledge base.")

    def generate_profile_response(self, query: str, documents: list, quality_metrics: dict) -> str:
        """Generate a response based on the current profile."""

        # This is a simplified response generation for demo purposes
        # In a real implementation, this would call the Strands agent

        top_doc = documents[0] if documents else {}
        content = top_doc.get('content', '')

        if self.current_profile == "conversational":
            return f"Based on the information I found, {content[:200]}..."

        elif self.current_profile == "knowledge_heavy":
            source_info = f"According to {top_doc.get('metadata', {}).get('title', 'the document')}"
            return f"{source_info}, here's a comprehensive overview: {content[:300]}..."

        elif self.current_profile == "precision_critical":
            confidence = quality_metrics.get('confidence_score', 0)
            return f"With {confidence:.1%} confidence based on verified sources: {content[:250]}..."

        elif self.current_profile == "creative":
            return f"Looking at this from a creative perspective: {content[:200]}... This suggests interesting possibilities for innovation."

        else:
            return f"Based on the retrieved information: {content[:200]}..."

    async def validate_quality(self, text: str):
        """Validate the quality of provided text."""

        print(f"\n🔍 Validating quality of: {text[:100]}...")

        # For demo, we'll validate against a generic query
        validation_result = validate_response_quality(
            response=text,
            query="Sample query for validation",
            retrieved_documents="[]",  # Empty for this demo
            profile_name=self.current_profile,
            detailed_analysis=True
        )

        validation_data = json.loads(validation_result)

        print(f"📊 Quality Analysis:")
        print(f"   Valid: {validation_data['is_valid']}")

        quality_scores = validation_data.get('quality_scores', {})
        print(f"   Grounding: {quality_scores.get('grounding_score', 0):.2f}")
        print(f"   Relevance: {quality_scores.get('relevance_score', 0):.2f}")
        print(f"   Confidence: {quality_scores.get('confidence_score', 0):.2f}")

        issues = validation_data.get('quality_issues', [])
        if issues:
            print(f"   Issues: {', '.join(issues)}")

        recommendations = validation_data.get('recommendations', [])
        if recommendations:
            print(f"   Recommendations:")
            for rec in recommendations:
                print(f"     - {rec}")

    async def show_stats(self):
        """Show system statistics."""

        from strands_tools.retrieval_tool import get_retrieval_stats
        from strands_tools.tenant_tool import get_tenant_stats

        print(f"\n📊 System Statistics:")
        print("=" * 30)

        # Retrieval stats
        retrieval_stats = get_retrieval_stats()
        stats_data = json.loads(retrieval_stats)

        print(f"🔍 Retrieval Engine:")
        print(f"   Initialized: {stats_data.get('initialized', False)}")
        print(f"   Documents: {stats_data.get('total_documents', 0)}")
        print(f"   Model: {stats_data.get('tool_config', {}).get('embedding_model', 'N/A')}")

        # Tenant stats
        tenant_stats = get_tenant_stats(self.tenant_id)
        tenant_data = json.loads(tenant_stats)

        if "error" not in tenant_data:
            print(f"👥 Tenant: {self.tenant_id}")
            usage_stats = tenant_data.get('usage_statistics', {})
            print(f"   Sessions: {usage_stats.get('sessions_created', 0)}")
            print(f"   Documents: {usage_stats.get('documents_added', 0)}")
            print(f"   Queries: {usage_stats.get('queries_processed', 0)}")

        print(f"⚙️  Current Profile: {self.current_profile}")
        print(f"🆔 Session ID: {self.session_id}")


async def main():
    """Main entry point for the demo."""

    demo = InteractiveDemo()
    await demo.run()


if __name__ == "__main__":
    print("Starting AWS Strands + Custom Context Management Demo...")
    asyncio.run(main())