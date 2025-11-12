#!/usr/bin/env python3
"""
Context Manager Tuning Profile Demonstration

This script demonstrates how different tuning profiles affect context manager behavior
by running the same test queries through all four profiles and comparing the results.

Usage:
    python demo_tuning_comparison.py

The script will:
1. Load all four tuning profiles (knowledge_heavy, precision_critical, conversational, creative)
2. Run a set of carefully chosen test queries through each profile
3. Display detailed comparisons showing how profiles affect context assembly and scoring
4. Generate summary metrics showing the differences between profiles
"""

import sys
import os
import json
from pathlib import Path
from typing import Dict, List, Any, Tuple
from datetime import datetime
import asyncio
from dataclasses import dataclass, asdict

# Add the shared directory to the path
sys.path.append(str(Path(__file__).parent))

from shared.context_manager.core import ContextManager, ContextPackage
from shared.utils.config import load_config
from shared.utils.tuning_profiles import TuningProfile, get_profile, list_profiles


@dataclass
class ComparisonResult:
    """Results from running a query through a specific profile."""
    profile_name: str
    query: str
    context_package: ContextPackage
    execution_time_ms: float
    profile_settings: Dict[str, Any]

    # Extracted metrics for easy comparison
    grounding_score: float
    relevance_score: float
    confidence_score: float
    token_count: int
    source_count: int
    message_count: int

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        result = asdict(self)
        # Convert the context_package to dict
        result['context_package'] = self.context_package.dict()
        return result


class TuningProfileComparator:
    """
    Compares different tuning profiles by running identical queries
    through each profile and analyzing the differences.
    """

    def __init__(self):
        self.config = load_config()
        self.profiles = {}
        self.context_managers = {}
        self.sample_documents = []

        # Load all available tuning profiles
        self._load_tuning_profiles()

        # Initialize context managers for each profile
        self._initialize_context_managers()

        # Load sample documents for RAG
        self._load_sample_documents()

    def _load_tuning_profiles(self):
        """Load all available tuning profiles."""
        print("Loading tuning profiles...")

        available_profiles = ['knowledge_heavy', 'precision_critical', 'conversational', 'creative']

        for profile_name in available_profiles:
            try:
                profile = get_profile(profile_name)
                self.profiles[profile_name] = profile
                print(f"  ✓ Loaded profile: {profile_name}")
            except Exception as e:
                print(f"  ✗ Failed to load profile {profile_name}: {e}")

        print(f"Successfully loaded {len(self.profiles)} profiles\n")

    def _initialize_context_managers(self):
        """Initialize a context manager for each tuning profile."""
        print("Initializing context managers...")

        for profile_name, profile in self.profiles.items():
            try:
                # Create context manager with the specific tuning profile
                cm = ContextManager(config=None, tuning_profile=profile)
                self.context_managers[profile_name] = cm
                print(f"  ✓ Initialized context manager for: {profile_name}")
            except Exception as e:
                print(f"  ✗ Failed to initialize context manager for {profile_name}: {e}")

        print(f"Successfully initialized {len(self.context_managers)} context managers\n")

    def _load_sample_documents(self):
        """Load sample documents to demonstrate RAG capabilities."""
        print("Loading sample documents for RAG demonstration...")

        # Load documents from files + some hardcoded samples
        self.sample_documents = []

        # Load actual document files
        documents_dir = Path(__file__).parent / "documents"
        if documents_dir.exists():
            for doc_file in documents_dir.glob("*.md"):
                try:
                    content = doc_file.read_text(encoding='utf-8')
                    metadata = {
                        "source": doc_file.stem.replace('_', ' ').title(),
                        "domain": self._infer_domain(doc_file.stem),
                        "type": "document",
                        "file": str(doc_file.name)
                    }
                    self.sample_documents.append({
                        "content": content,
                        "metadata": metadata
                    })
                    print(f"    ✓ Loaded: {doc_file.name}")
                except Exception as e:
                    print(f"    ✗ Failed to load {doc_file.name}: {e}")

        # Add some hardcoded samples for comparison
        hardcoded_samples = [
            {
                "content": """
                Artificial Intelligence (AI) refers to the simulation of human intelligence in machines
                that are programmed to think and learn like humans. The term may also be applied to any
                machine that exhibits traits associated with a human mind such as learning and problem-solving.

                Key areas of AI include:
                - Machine Learning: Systems that can learn and improve from experience
                - Natural Language Processing: Understanding and generating human language
                - Computer Vision: Interpreting and analyzing visual information
                - Robotics: Physical AI systems that can interact with the environment

                AI has applications in healthcare, finance, transportation, entertainment, and many other fields.
                """,
                "metadata": {"source": "AI Overview", "domain": "technology", "type": "educational"}
            },
            {
                "content": """
                Financial risk management is the practice of identifying, analyzing, and mitigating financial
                risks to minimize potential losses. Key principles include:

                1. Risk Identification: Systematic identification of potential financial risks
                2. Risk Assessment: Quantifying the probability and impact of identified risks
                3. Risk Mitigation: Implementing strategies to reduce or eliminate risks
                4. Risk Monitoring: Continuous monitoring of risk exposure and effectiveness of mitigation

                Common financial risks include market risk, credit risk, liquidity risk, and operational risk.
                Effective risk management requires both quantitative analysis and qualitative judgment.
                """,
                "metadata": {"source": "Financial Risk Guide", "domain": "finance", "type": "professional"}
            },
            {
                "content": """
                Climate change refers to long-term shifts in global temperatures and weather patterns.
                While climate variations are natural, scientific evidence shows that human activities
                have been the dominant driver of climate change since the 1950s.

                Primary causes include:
                - Greenhouse gas emissions from fossil fuel burning
                - Deforestation and land use changes
                - Industrial processes and agriculture

                Impacts include rising sea levels, extreme weather events, ecosystem disruption,
                and threats to food security. Mitigation strategies focus on reducing emissions
                through renewable energy, efficiency improvements, and sustainable practices.
                """,
                "metadata": {"source": "Climate Science Report", "domain": "environment", "type": "scientific"}
            },
            {
                "content": """
                Customer service excellence is achieved through consistent delivery of helpful,
                friendly, and efficient support that exceeds customer expectations. Best practices include:

                - Active listening to understand customer needs
                - Empathy and patience in all interactions
                - Clear communication and timely responses
                - Proactive problem-solving and follow-up
                - Continuous training and improvement

                Modern customer service leverages technology like chatbots, CRM systems, and
                self-service portals while maintaining the human touch for complex issues.
                Great customer service builds loyalty and drives business growth.
                """,
                "metadata": {"source": "Customer Service Manual", "domain": "business", "type": "operational"}
            },
            {
                "content": """
                Creative writing is the art of crafting original written works that express ideas,
                emotions, and stories in an imaginative way. Key elements include:

                - Character Development: Creating believable, engaging characters
                - Plot Structure: Building compelling narratives with conflict and resolution
                - Setting: Establishing vivid, immersive environments
                - Voice and Style: Developing a unique authorial voice
                - Theme: Exploring meaningful ideas and messages

                Techniques include showing vs. telling, dialogue, metaphor, symbolism,
                and sensory details. Regular practice, reading widely, and seeking feedback
                are essential for developing creative writing skills.
                """,
                "metadata": {"source": "Writing Craft Guide", "domain": "literature", "type": "creative"}
            }
        ]

        # Combine loaded documents with hardcoded samples
        self.sample_documents.extend(hardcoded_samples)
        print(f"    ✓ Total documents loaded: {len(self.sample_documents)}")

    def _infer_domain(self, filename: str) -> str:
        """Infer domain from filename."""
        if 'tech' in filename or 'leader' in filename:
            return 'technology'
        elif 'weather' in filename:
            return 'weather'
        elif 'project' in filename or 'management' in filename:
            return 'business'
        elif 'website' in filename or 'redesign' in filename:
            return 'design'
        else:
            return 'general'

        # Add documents to each context manager
        tenant_id = "demo_tenant"
        for profile_name, cm in self.context_managers.items():
            try:
                documents = [doc["content"] for doc in self.sample_documents]
                metadata = [doc["metadata"] for doc in self.sample_documents]

                cm.add_documents(
                    documents=documents,
                    tenant_id=tenant_id,
                    metadata=metadata
                )
                print(f"  ✓ Added {len(documents)} documents to {profile_name} context manager")
            except Exception as e:
                print(f"  ✗ Failed to add documents to {profile_name}: {e}")

        print(f"Successfully loaded {len(self.sample_documents)} sample documents\n")

    def get_test_queries(self) -> List[Tuple[str, str]]:
        """
        Get test queries designed to showcase different profile strengths.

        Returns:
            List of (query_name, query_text) tuples
        """
        return [
            (
                "Knowledge Query",
                "What are the key principles and best practices for financial risk management in modern organizations?"
            ),
            (
                "Precision Query",
                "Calculate the compound annual growth rate (CAGR) formula and explain when it should be used in financial analysis."
            ),
            (
                "Conversational Query",
                "I'm feeling overwhelmed with work lately. What are some practical strategies to manage stress and improve work-life balance?"
            ),
            (
                "Creative Query",
                "Generate 5 unique and memorable marketing slogans for a new sustainable fashion brand targeting environmentally conscious millennials."
            )
        ]

    async def run_comparison(self, query_name: str, query: str, tenant_id: str = "demo_tenant") -> List[ComparisonResult]:
        """
        Run a query through all tuning profiles and collect results.

        Args:
            query_name: Descriptive name for the query
            query: The actual query text
            tenant_id: Tenant identifier for multi-tenant isolation

        Returns:
            List of ComparisonResult objects, one for each profile
        """
        results = []

        print(f"\n{'='*60}")
        print(f"Running Query: {query_name}")
        print(f"{'='*60}")
        print(f"Query: {query}\n")

        for profile_name in self.profiles.keys():
            cm = self.context_managers[profile_name]

            print(f"Profile: {profile_name.upper()}")
            print("-" * 40)

            try:
                # Record start time
                import time
                start_time = time.time()

                # Build context with the profile and generate LLM response
                context_package = cm.build_context(
                    query=query,
                    tenant_id=tenant_id,
                    session_id=f"demo_session_{profile_name}",
                    generate_response=True
                )

                # Record execution time
                execution_time_ms = (time.time() - start_time) * 1000

                # Get profile settings
                profile_settings = cm.get_profile_settings()

                # Create comparison result
                result = ComparisonResult(
                    profile_name=profile_name,
                    query=query,
                    context_package=context_package,
                    execution_time_ms=execution_time_ms,
                    profile_settings=profile_settings,
                    grounding_score=context_package.grounding_score,
                    relevance_score=context_package.relevance_score,
                    confidence_score=context_package.confidence_score,
                    token_count=context_package.token_count,
                    source_count=context_package.source_count,
                    message_count=len(context_package.messages)
                )

                results.append(result)

                # Display key metrics in a compact format
                print(f"⏱️  Time: {execution_time_ms:.0f}ms │ 📚 Docs: {context_package.source_count} │ 🎯 Grounding: {context_package.grounding_score:.3f} │ 🔥 Temp: {profile_settings.get('temperature', 'N/A')}")
                print(f"📊 Confidence: {context_package.confidence_score:.3f} │ 📝 Tokens: {context_package.token_count} │ 🎪 Style: {context_package.prompt_template_used}")

                # Show concise LLM response
                if context_package.llm_response:
                    print(f"\\n💬 Response Preview:")
                    response_preview = context_package.llm_response[:150] + "..." if len(context_package.llm_response) > 150 else context_package.llm_response
                    print(f"   {response_preview}")
                else:
                    print(f"\\n❌ No response generated")

                print()

            except Exception as e:
                print(f"ERROR: Failed to process query with {profile_name}: {e}")
                print()

        return results

    def show_response_style_examples(self, all_results: List[List[ComparisonResult]]):
        """Show actual response examples demonstrating different styles."""

        # Get first query results for style demonstration
        if not all_results or not all_results[0]:
            return

        first_query_results = all_results[0]

        style_descriptions = {
            'knowledge_heavy': '📚 Academic/Research Style',
            'precision_critical': '🎯 Clinical/Precise Style',
            'conversational': '💬 Natural/Casual Style',
            'creative': '🎨 Creative/Innovative Style'
        }

        for result in first_query_results:
            if result.context_package.llm_response:
                style_name = style_descriptions.get(result.profile_name, result.profile_name)
                print(f"\n{style_name}:")

                # Show first 200 characters of response to demonstrate style
                response_sample = result.context_package.llm_response[:200]
                if len(result.context_package.llm_response) > 200:
                    response_sample += "..."

                # Add indentation for readability
                indented_response = '\n'.join(f"  {line}" for line in response_sample.split('\n'))
                print(indented_response)

                # Show key characteristics
                characteristics = []
                if result.context_package.source_count > 8:
                    characteristics.append("📖 Comprehensive sourcing")
                if result.profile_settings.get('temperature', 0) <= 0.2:
                    characteristics.append("🔒 Conservative/Factual")
                elif result.profile_settings.get('temperature', 0) >= 0.8:
                    characteristics.append("🚀 Creative/Expressive")
                if result.context_package.grounding_score > 0.8:
                    characteristics.append("⚓ Well-grounded")
                if 'citations' in result.context_package.llm_response.lower() or '[' in result.context_package.llm_response:
                    characteristics.append("📝 Includes citations")

                if characteristics:
                    print(f"  └─ {' • '.join(characteristics)}")

    def display_comparison_summary(self, all_results: List[List[ComparisonResult]]):
        """Display a comprehensive summary comparing all profiles across all queries."""

        print(f"\n{'='*80}")
        print("🎯 TUNING PROFILE COMPARISON SUMMARY")
        print(f"{'='*80}")

        # Group results by profile
        profile_results = {}
        for query_results in all_results:
            for result in query_results:
                if result.profile_name not in profile_results:
                    profile_results[result.profile_name] = []
                profile_results[result.profile_name].append(result)

        # Calculate averages for each profile
        profile_averages = {}
        for profile_name, results in profile_results.items():
            if results:
                profile_averages[profile_name] = {
                    'avg_grounding_score': sum(r.grounding_score for r in results) / len(results),
                    'avg_relevance_score': sum(r.relevance_score for r in results) / len(results),
                    'avg_confidence_score': sum(r.confidence_score for r in results) / len(results),
                    'avg_token_count': sum(r.token_count for r in results) / len(results),
                    'avg_source_count': sum(r.source_count for r in results) / len(results),
                    'avg_execution_time': sum(r.execution_time_ms for r in results) / len(results),
                    'total_queries': len(results)
                }

        # Display visual comparison table
        print("\n📊 PROFILE PERFORMANCE COMPARISON")
        print("="*90)
        print(f"{'Profile':<18} │ {'Docs':<4} │ {'Temp':<4} │ {'Grounding':<9} │ {'Tokens':<6} │ {'Time':<7} │ {'Style':<12}")
        print("─"*18 + "┼" + "─"*6 + "┼" + "─"*6 + "┼" + "─"*11 + "┼" + "─"*8 + "┼" + "─"*9 + "┼" + "─"*12)

        # Style descriptions for each profile
        style_map = {
            'knowledge_heavy': 'Academic',
            'precision_critical': 'Clinical',
            'conversational': 'Casual',
            'creative': 'Innovative'
        }

        for profile_name, averages in profile_averages.items():
            profile = self.profiles[profile_name]
            style = style_map.get(profile_name, 'Unknown')
            print(f"{profile_name:<18} │ {averages['avg_source_count']:>4.0f} │ {profile.temperature:>4.1f} │ {averages['avg_grounding_score']:>9.3f} │ {averages['avg_token_count']:>6.0f} │ {averages['avg_execution_time']:>7.0f} │ {style:<12}")

        print("="*90)

        # Profile characteristics analysis
        print(f"\n{'PROFILE CHARACTERISTICS ANALYSIS'}")
        print("-" * 80)

        for profile_name in profile_averages.keys():
            profile = self.profiles[profile_name]
            print(f"\n{profile_name.upper()}:")
            print(f"  Description: {profile.description}")
            print(f"  Use Cases: {', '.join(profile.use_cases)}")
            print(f"  Max Results: {profile.max_results}")
            print(f"  Temperature: {profile.temperature}")
            print(f"  Grounding Minimum: {profile.grounding_minimum}")
            print(f"  Context Window: {profile.context_window_size}")
            print(f"  Retrieval Strategy: {profile.retrieval_strategy.value}")

        # Performance insights
        print(f"\n{'PERFORMANCE INSIGHTS'}")
        print("-" * 80)

        # Find extremes
        highest_grounding = max(profile_averages.keys(),
                              key=lambda p: profile_averages[p]['avg_grounding_score'])
        highest_relevance = max(profile_averages.keys(),
                              key=lambda p: profile_averages[p]['avg_relevance_score'])
        fastest = min(profile_averages.keys(),
                     key=lambda p: profile_averages[p]['avg_execution_time'])
        most_sources = max(profile_averages.keys(),
                          key=lambda p: profile_averages[p]['avg_source_count'])
        most_efficient = min(profile_averages.keys(),
                           key=lambda p: profile_averages[p]['avg_token_count'])

        print(f"🎯 Highest Grounding Score: {highest_grounding} ({profile_averages[highest_grounding]['avg_grounding_score']:.3f})")
        print(f"🎯 Highest Relevance Score: {highest_relevance} ({profile_averages[highest_relevance]['avg_relevance_score']:.3f})")
        print(f"⚡ Fastest Execution: {fastest} ({profile_averages[fastest]['avg_execution_time']:.1f}ms)")
        print(f"📚 Most Sources Retrieved: {most_sources} ({profile_averages[most_sources]['avg_source_count']:.1f} docs)")
        print(f"🔧 Most Token Efficient: {most_efficient} ({profile_averages[most_efficient]['avg_token_count']:.0f} tokens)")

        # Response style examples
        print(f"\n{'RESPONSE STYLE EXAMPLES'}")
        print("-" * 80)
        self.show_response_style_examples(all_results)

        # Recommendations
        print(f"\n{'RECOMMENDATIONS BY USE CASE'}")
        print("-" * 80)
        print("📊 For Research & Analysis → Use 'knowledge_heavy' for comprehensive coverage")
        print("🎯 For High-Stakes Decisions → Use 'precision_critical' for accuracy")
        print("💬 For User Interaction → Use 'conversational' for natural responses")
        print("🎨 For Content Creation → Use 'creative' for diverse inspiration")

    async def run_full_demo(self):
        """Run the complete demonstration with all test queries and profiles."""
        print("🚀 Starting Context Manager Tuning Profile Demonstration")
        print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Profiles Available: {', '.join(self.profiles.keys())}")
        print(f"Sample Documents Loaded: {len(self.sample_documents)}\n")

        # Get test queries
        test_queries = self.get_test_queries()
        all_results = []

        # Run each query through all profiles
        for query_name, query in test_queries:
            results = await self.run_comparison(query_name, query)
            all_results.append(results)

        # Display comprehensive summary
        self.display_comparison_summary(all_results)

        print(f"\n{'='*80}")
        print("✅ Demonstration Complete!")
        print("This demo showed how different tuning profiles affect:")
        print("  • Context retrieval and assembly")
        print("  • Quality scoring and confidence")
        print("  • Token usage and performance")
        print("  • Response characteristics and behavior")
        print(f"{'='*80}")

        return all_results

    async def run_quick_demo(self):
        """Run a quick demo with one representative query."""
        print(f"\n{'='*80}")
        print("🚀 QUICK CONTEXT MANAGER TUNING DEMO")
        print("Demonstrating tuning effects with a single representative query")
        print(f"{'='*80}")

        # Load sample documents
        self._load_sample_documents()

        # Use only the first test query (knowledge query is most demonstrative)
        test_queries = self.get_test_queries()
        query_name, query = test_queries[0]

        print(f"\n🎯 Testing Query: {query_name}")
        print(f"Query: {query}")

        # Run comparison
        results = await self.run_comparison(query_name, query)

        # Display simplified summary
        self.display_quick_summary([results])

        print(f"\n{'='*80}")
        print("✅ Quick Demo Complete!")
        print("Run without --quick flag for comprehensive testing across multiple queries.")
        print(f"{'='*80}")

        return results

    async def run_single_profile_demo(self, profile_name: str):
        """Run demo for a single profile."""
        if profile_name not in self.profiles:
            print(f"❌ Error: Profile '{profile_name}' not found.")
            print(f"Available profiles: {', '.join(self.profiles.keys())}")
            return

        print(f"\n{'='*80}")
        print(f"🎯 SINGLE PROFILE DEMO: {profile_name.upper()}")
        print(f"{'='*80}")

        # Load sample documents
        self._load_sample_documents()

        # Get test queries
        test_queries = self.get_test_queries()
        cm = self.context_managers[profile_name]

        for query_name, query in test_queries:
            print(f"\n{'='*60}")
            print(f"Query: {query_name}")
            print(f"{'='*60}")
            print(f"Text: {query}\n")

            try:
                import time
                start_time = time.time()

                context_package = cm.build_context(
                    query=query,
                    tenant_id="demo_tenant",
                    session_id=f"single_profile_demo_{profile_name}",
                    generate_response=True
                )

                execution_time_ms = (time.time() - start_time) * 1000
                profile_settings = cm.get_profile_settings()

                # Display results
                print(f"⏱️  Time: {execution_time_ms:.0f}ms │ 📚 Docs: {context_package.source_count} │ 🎯 Grounding: {context_package.grounding_score:.3f}")
                print(f"📊 Confidence: {context_package.confidence_score:.3f} │ 📝 Tokens: {context_package.token_count}")

                if context_package.llm_response:
                    print(f"\n💬 Response:")
                    print(f"   {context_package.llm_response[:300]}...")

            except Exception as e:
                print(f"❌ Error: {e}")

        print(f"\n{'='*80}")
        print(f"✅ Single Profile Demo Complete for {profile_name}")
        print(f"{'='*80}")

    def display_quick_summary(self, all_results: List[List[ComparisonResult]]):
        """Display a simplified summary for quick demo."""
        if not all_results or not all_results[0]:
            return

        results = all_results[0]

        print(f"\n📊 QUICK COMPARISON RESULTS")
        print("="*70)
        print(f"{'Profile':<18} │ {'Docs':<4} │ {'Temp':<4} │ {'Grounding':<9} │ {'Tokens':<6} │ {'Style':<12}")
        print("─"*18 + "┼" + "─"*6 + "┼" + "─"*6 + "┼" + "─"*11 + "┼" + "─"*8 + "┼" + "─"*12)

        style_map = {
            'knowledge_heavy': 'Academic',
            'precision_critical': 'Clinical',
            'conversational': 'Casual',
            'creative': 'Innovative'
        }

        for result in results:
            profile = self.profiles[result.profile_name]
            style = style_map.get(result.profile_name, 'Unknown')
            print(f"{result.profile_name:<18} │ {result.source_count:>4} │ {profile.temperature:>4.1f} │ {result.grounding_score:>9.3f} │ {result.token_count:>6} │ {style:<12}")

        print("="*70)

        # Show key insights
        print(f"\n🎯 KEY INSIGHTS:")
        highest_grounding = max(results, key=lambda r: r.grounding_score)
        most_creative = max(results, key=lambda r: self.profiles[r.profile_name].temperature)
        most_sources = max(results, key=lambda r: r.source_count)
        fastest = min(results, key=lambda r: r.execution_time_ms)

        print(f"  • Most Grounded: {highest_grounding.profile_name} ({highest_grounding.grounding_score:.3f})")
        print(f"  • Most Creative: {most_creative.profile_name} (temp {self.profiles[most_creative.profile_name].temperature})")
        print(f"  • Most Sources: {most_sources.profile_name} ({most_sources.source_count} docs)")
        print(f"  • Fastest: {fastest.profile_name} ({fastest.execution_time_ms:.0f}ms)")


async def main():
    """Main entry point for the demonstration."""
    import argparse

    parser = argparse.ArgumentParser(description='Context Manager Tuning Profile Demonstration')
    parser.add_argument('--quick', action='store_true',
                       help='Run quick demo with one representative query per profile')
    parser.add_argument('--profile', type=str,
                       help='Run demo for specific profile only (knowledge_heavy, precision_critical, conversational, creative)')

    args = parser.parse_args()

    try:
        comparator = TuningProfileComparator()

        if args.quick:
            await comparator.run_quick_demo()
        elif args.profile:
            await comparator.run_single_profile_demo(args.profile)
        else:
            await comparator.run_full_demo()

    except KeyboardInterrupt:
        print("\n\n⚠️  Demonstration interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Error during demonstration: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # Run the demonstration
    asyncio.run(main())