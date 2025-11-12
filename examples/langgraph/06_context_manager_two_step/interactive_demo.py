#!/usr/bin/env python3
"""
Interactive Context Manager Tuning Profile Demo

This script provides an interactive interface for testing context manager
tuning profiles with custom queries and real-time configuration adjustments.

Usage:
    python interactive_demo.py

Features:
- Test custom queries with any tuning profile
- Real-time profile parameter adjustments
- Side-by-side profile comparisons
- Performance metrics and analysis
- Export results for further analysis
"""

import sys
import os
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
import asyncio
from datetime import datetime

# Add the shared directory to the path
sys.path.append(str(Path(__file__).parent))

from shared.context_manager.core import ContextManager, ContextPackage
from shared.utils.config import load_config
from shared.utils.tuning_profiles import TuningProfile, get_profile, list_profiles, TuningProfileManager


class InteractiveTuningDemo:
    """Interactive interface for testing and comparing tuning profiles."""

    def __init__(self):
        self.config = load_config()
        self.profile_manager = TuningProfileManager()
        self.context_managers = {}
        self.current_profile = None
        self.session_history = []

        # Load sample documents
        self._load_sample_documents()

    def _load_sample_documents(self):
        """Load sample documents for RAG demonstration."""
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
                except Exception as e:
                    print(f"Failed to load {doc_file.name}: {e}")

        # Add some hardcoded samples
        hardcoded_samples = [
            {
                "content": """
                Machine learning is a subset of artificial intelligence (AI) that provides systems
                the ability to automatically learn and improve from experience without being explicitly
                programmed. ML focuses on developing computer programs that can access data and use it
                to learn for themselves. Key types include supervised learning, unsupervised learning,
                and reinforcement learning. Common applications include recommendation systems, fraud
                detection, image recognition, and natural language processing.
                """,
                "metadata": {"source": "ML Fundamentals", "domain": "technology"}
            },
            {
                "content": """
                Sustainable investing involves making investment decisions based on environmental,
                social, and governance (ESG) factors alongside traditional financial analysis.
                This approach considers long-term environmental and societal impact while seeking
                competitive financial returns. Strategies include negative screening, positive
                screening, thematic investing, and impact investing. The market has grown
                significantly as investors increasingly recognize that ESG factors can materially
                affect risk and return profiles.
                """,
                "metadata": {"source": "ESG Investment Guide", "domain": "finance"}
            },
            {
                "content": """
                Effective communication is the cornerstone of successful relationships, both personal
                and professional. Key principles include active listening, clear articulation,
                empathy, and non-verbal awareness. Barriers to communication include assumptions,
                emotional reactions, and cultural differences. To improve communication, practice
                paraphrasing, ask clarifying questions, maintain eye contact, and be mindful of
                your tone and body language. Regular feedback helps ensure messages are understood
                as intended.
                """,
                "metadata": {"source": "Communication Skills", "domain": "interpersonal"}
            }
        ]

        # Combine loaded documents with hardcoded samples
        self.sample_documents.extend(hardcoded_samples)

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

    def display_welcome(self):
        """Display welcome message and instructions."""
        print("🚀 Interactive Context Manager Tuning Demo")
        print("=" * 60)
        print("Welcome! This interactive demo lets you:")
        print("  • Test custom queries with different tuning profiles")
        print("  • Compare profiles side-by-side")
        print("  • Adjust profile parameters in real-time")
        print("  • Analyze performance metrics")
        print("  • Export results for analysis")
        print("\nAvailable commands:")
        print("  • 'list' - Show available profiles")
        print("  • 'load <profile>' - Load a specific profile")
        print("  • 'compare' - Compare multiple profiles")
        print("  • 'query <text>' - Test a query with current profile")
        print("  • 'adjust' - Adjust current profile parameters")
        print("  • 'export' - Export session results")
        print("  • 'help' - Show this help message")
        print("  • 'quit' - Exit the demo")
        print("=" * 60)

    def display_available_profiles(self):
        """Display all available tuning profiles."""
        profiles = self.profile_manager.list_profiles()

        print("\n📋 Available Tuning Profiles:")
        print("-" * 50)

        for profile_name in profiles:
            try:
                profile = self.profile_manager.get_profile(profile_name)
                print(f"  • {profile_name}")
                print(f"    Description: {profile.description}")
                print(f"    Use Cases: {', '.join(profile.use_cases[:3])}...")
                print(f"    Temperature: {profile.temperature}")
                print(f"    Max Results: {profile.max_results}")
                print()
            except Exception as e:
                print(f"  • {profile_name} (Error loading: {e})")

    def load_profile(self, profile_name: str) -> bool:
        """
        Load a specific tuning profile.

        Args:
            profile_name: Name of the profile to load

        Returns:
            True if successful, False otherwise
        """
        try:
            profile = self.profile_manager.get_profile(profile_name)

            # Create context manager with this profile
            cm = ContextManager(config=None, tuning_profile=profile)

            # Add sample documents
            tenant_id = "interactive_demo"
            documents = [doc["content"] for doc in self.sample_documents]
            metadata = [doc["metadata"] for doc in self.sample_documents]

            cm.add_documents(
                documents=documents,
                tenant_id=tenant_id,
                metadata=metadata
            )

            self.current_profile = profile
            self.context_managers[profile_name] = cm

            print(f"\n✅ Successfully loaded profile: {profile_name}")
            print(f"Description: {profile.description}")
            print(f"Key Settings:")
            print(f"  • Temperature: {profile.temperature}")
            print(f"  • Max Results: {profile.max_results}")
            print(f"  • Context Window: {profile.context_window_size}")
            print(f"  • Grounding Minimum: {profile.grounding_minimum}")
            print(f"  • Retrieval Strategy: {profile.retrieval_strategy.value}")

            return True

        except Exception as e:
            print(f"\n❌ Failed to load profile '{profile_name}': {e}")
            return False

    def test_query(self, query: str):
        """
        Test a query with the current profile.

        Args:
            query: The query to test
        """
        if not self.current_profile:
            print("\n⚠️  No profile loaded. Use 'load <profile_name>' first.")
            return

        profile_name = self.current_profile.profile_name
        cm = self.context_managers.get(profile_name)

        if not cm:
            print("\n⚠️  Context manager not initialized. Please reload the profile.")
            return

        print(f"\n🔍 Testing Query with Profile: {profile_name}")
        print("-" * 60)
        print(f"Query: {query}")
        print()

        try:
            import time
            start_time = time.time()

            # Build context and generate LLM response
            context_package = cm.build_context(
                query=query,
                tenant_id="interactive_demo",
                session_id="interactive_session",
                generate_response=True
            )

            execution_time = (time.time() - start_time) * 1000

            # Display results
            print("📊 Results:")
            print(f"  Execution Time: {execution_time:.1f}ms")
            print(f"  Retrieved Documents: {context_package.source_count}")
            print(f"  Grounding Score: {context_package.grounding_score:.3f}")
            print(f"  Relevance Score: {context_package.relevance_score:.3f}")
            print(f"  Confidence Score: {context_package.confidence_score:.3f}")
            print(f"  Token Count: {context_package.token_count}")
            print(f"  Messages Included: {len(context_package.messages)}")

            # Show LLM response
            if context_package.llm_response:
                print(f"\\n💬 LLM Response:")
                print(f"{'='*60}")
                print(context_package.llm_response)
                print(f"{'='*60}")

                # Show response metadata
                if context_package.response_metadata:
                    metadata = context_package.response_metadata
                    print(f"\\n🔧 Response Generation:")
                    print(f"  Generation Time: {metadata.get('generation_time_ms', 0):.1f}ms")
                    print(f"  Response Length: {metadata.get('response_length', 0)} characters")
                    print(f"  Temperature Used: {metadata.get('temperature', 'N/A')}")
                    print(f"  Profile: {metadata.get('profile_name', 'unknown')}")

                # Show prompt and context information
                if context_package.final_prompt:
                    print(f"\\n🔧 Prompt & Context Details:")
                    print(f"  Template Used: {context_package.prompt_template_used}")
                    print(f"  Context Sections: {len(context_package.context_sections)}")

                    # Show context sections summary
                    if context_package.context_sections:
                        print(f"\\n  📋 Context Sections:")
                        for i, section in enumerate(context_package.context_sections, 1):
                            section_preview = section[:80] + "..." if len(section) > 80 else section
                            print(f"     {i}. {section_preview}")

                    # Show full prompt
                    print(f"\\n  📝 Final Prompt:")
                    print(f"  {'='*60}")
                    print(context_package.final_prompt)
                    print(f"  {'='*60}")
            else:
                print(f"\\n❌ No LLM response generated")

            # Show retrieved documents
            if context_package.retrieved_documents:
                print(f"\n📚 Retrieved Documents:")
                for i, doc in enumerate(context_package.retrieved_documents, 1):
                    score = doc.get('score', 0.0)
                    source = doc.get('metadata', {}).get('source', 'Unknown')
                    content_preview = doc.get('content', '')[:100] + "..." if len(doc.get('content', '')) > 100 else doc.get('content', '')
                    print(f"  {i}. {source} (Score: {score:.3f})")
                    print(f"     {content_preview}")

            # Store result in session history
            self.session_history.append({
                'timestamp': datetime.now().isoformat(),
                'profile': profile_name,
                'query': query,
                'execution_time_ms': execution_time,
                'grounding_score': context_package.grounding_score,
                'relevance_score': context_package.relevance_score,
                'confidence_score': context_package.confidence_score,
                'token_count': context_package.token_count,
                'source_count': context_package.source_count
            })

        except Exception as e:
            print(f"\n❌ Error processing query: {e}")

    def compare_profiles(self, query: str, profile_names: List[str]):
        """
        Compare multiple profiles with the same query.

        Args:
            query: Query to test
            profile_names: List of profile names to compare
        """
        print(f"\n🔄 Comparing Profiles")
        print("=" * 60)
        print(f"Query: {query}")
        print()

        results = []

        for profile_name in profile_names:
            try:
                # Load profile if not already loaded
                if profile_name not in self.context_managers:
                    success = self.load_profile(profile_name)
                    if not success:
                        continue

                cm = self.context_managers[profile_name]

                import time
                start_time = time.time()

                context_package = cm.build_context(
                    query=query,
                    tenant_id="interactive_demo",
                    session_id=f"compare_session_{profile_name}",
                    generate_response=True
                )

                execution_time = (time.time() - start_time) * 1000

                results.append({
                    'profile': profile_name,
                    'execution_time_ms': execution_time,
                    'grounding_score': context_package.grounding_score,
                    'relevance_score': context_package.relevance_score,
                    'confidence_score': context_package.confidence_score,
                    'token_count': context_package.token_count,
                    'source_count': context_package.source_count
                })

                print(f"✅ {profile_name}: G:{context_package.grounding_score:.3f} R:{context_package.relevance_score:.3f} C:{context_package.confidence_score:.3f} T:{context_package.token_count}")

            except Exception as e:
                print(f"❌ {profile_name}: Error - {e}")

        # Display comparison table
        if results:
            print(f"\n📊 Detailed Comparison:")
            print("-" * 80)
            print(f"{'Profile':<20} {'Grounding':<10} {'Relevance':<10} {'Confidence':<11} {'Tokens':<7} {'Sources':<7} {'Time(ms)'}")
            print("-" * 80)

            for result in results:
                print(f"{result['profile']:<20} "
                      f"{result['grounding_score']:<10.3f} "
                      f"{result['relevance_score']:<10.3f} "
                      f"{result['confidence_score']:<11.3f} "
                      f"{result['token_count']:<7} "
                      f"{result['source_count']:<7} "
                      f"{result['execution_time_ms']:.1f}")

    def adjust_profile_parameters(self):
        """Interactively adjust current profile parameters."""
        if not self.current_profile:
            print("\n⚠️  No profile loaded. Use 'load <profile_name>' first.")
            return

        print(f"\n⚙️  Adjusting Profile: {self.current_profile.profile_name}")
        print("-" * 50)

        adjustable_params = {
            'temperature': ('Generation temperature (0.0-2.0)', self.current_profile.temperature),
            'max_results': ('Max retrieval results (1-20)', self.current_profile.max_results),
            'similarity_threshold': ('Similarity threshold (0.0-1.0)', self.current_profile.similarity_threshold),
            'grounding_minimum': ('Grounding minimum (0.0-1.0)', self.current_profile.grounding_minimum),
            'confidence_minimum': ('Confidence minimum (0.0-1.0)', self.current_profile.confidence_minimum),
        }

        print("Current values:")
        for param, (description, value) in adjustable_params.items():
            print(f"  {param}: {value} - {description}")

        print("\nEnter new values (press Enter to keep current value):")

        adjustments = {}
        for param, (description, current_value) in adjustable_params.items():
            while True:
                try:
                    user_input = input(f"{param} ({current_value}): ").strip()
                    if not user_input:
                        break

                    new_value = float(user_input)

                    # Validate ranges
                    if param == 'temperature' and not (0.0 <= new_value <= 2.0):
                        print("  Temperature must be between 0.0 and 2.0")
                        continue
                    elif param == 'max_results' and not (1 <= new_value <= 20):
                        print("  Max results must be between 1 and 20")
                        continue
                    elif param in ['similarity_threshold', 'grounding_minimum', 'confidence_minimum'] and not (0.0 <= new_value <= 1.0):
                        print("  Value must be between 0.0 and 1.0")
                        continue

                    adjustments[param] = new_value
                    break

                except ValueError:
                    print("  Please enter a valid number")

        if adjustments:
            # Apply adjustments to current profile
            for param, value in adjustments.items():
                setattr(self.current_profile, param, value)

            # Reinitialize context manager with adjusted profile
            profile_name = self.current_profile.profile_name
            self.context_managers[profile_name] = ContextManager(config=None, tuning_profile=self.current_profile)

            # Re-add documents
            cm = self.context_managers[profile_name]
            tenant_id = "interactive_demo"
            documents = [doc["content"] for doc in self.sample_documents]
            metadata = [doc["metadata"] for doc in self.sample_documents]
            cm.add_documents(documents=documents, tenant_id=tenant_id, metadata=metadata)

            print(f"\n✅ Applied {len(adjustments)} parameter adjustments to {profile_name}")
        else:
            print("\n📝 No changes made")

    def export_session(self):
        """Export session results to a JSON file."""
        if not self.session_history:
            print("\n📝 No session data to export")
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"tuning_demo_session_{timestamp}.json"

        export_data = {
            'session_info': {
                'timestamp': datetime.now().isoformat(),
                'total_queries': len(self.session_history),
                'profiles_used': list(set(result['profile'] for result in self.session_history))
            },
            'results': self.session_history
        }

        try:
            with open(filename, 'w') as f:
                json.dump(export_data, f, indent=2)

            print(f"\n💾 Session exported to: {filename}")
            print(f"   Total queries: {len(self.session_history)}")
            print(f"   Profiles used: {', '.join(export_data['session_info']['profiles_used'])}")

        except Exception as e:
            print(f"\n❌ Failed to export session: {e}")

    def show_help(self):
        """Display help information."""
        print("\n📖 Interactive Demo Commands:")
        print("-" * 50)
        print("list                    - Show available profiles")
        print("load <profile>          - Load a specific profile")
        print("query <text>            - Test a query with current profile")
        print("compare <query>         - Compare all profiles with a query")
        print("adjust                  - Adjust current profile parameters")
        print("export                  - Export session results to JSON")
        print("history                 - Show session query history")
        print("help                    - Show this help message")
        print("quit                    - Exit the demo")
        print("\nExamples:")
        print("  load conversational")
        print("  query What is machine learning?")
        print("  compare What are the risks of AI?")

    def show_history(self):
        """Show session query history."""
        if not self.session_history:
            print("\n📝 No queries in session history")
            return

        print(f"\n📊 Session History ({len(self.session_history)} queries)")
        print("-" * 80)
        print(f"{'#':<3} {'Profile':<20} {'Confidence':<11} {'Tokens':<7} {'Time(ms)':<9} {'Query Preview'}")
        print("-" * 80)

        for i, result in enumerate(self.session_history, 1):
            query_preview = result['query'][:40] + "..." if len(result['query']) > 40 else result['query']
            print(f"{i:<3} "
                  f"{result['profile']:<20} "
                  f"{result['confidence_score']:<11.3f} "
                  f"{result['token_count']:<7} "
                  f"{result['execution_time_ms']:<9.1f} "
                  f"{query_preview}")

    async def run_interactive_session(self):
        """Run the main interactive session loop."""
        self.display_welcome()

        while True:
            try:
                # Show current profile in prompt
                profile_indicator = f"[{self.current_profile.profile_name}]" if self.current_profile else "[no profile]"
                command = input(f"\n{profile_indicator} tuning-demo> ").strip()

                if not command:
                    continue

                parts = command.split(maxsplit=1)
                cmd = parts[0].lower()
                args = parts[1] if len(parts) > 1 else ""

                if cmd == "quit" or cmd == "exit":
                    print("\n👋 Goodbye!")
                    break

                elif cmd == "help":
                    self.show_help()

                elif cmd == "list":
                    self.display_available_profiles()

                elif cmd == "load":
                    if not args:
                        print("\n⚠️  Usage: load <profile_name>")
                        self.display_available_profiles()
                    else:
                        self.load_profile(args)

                elif cmd == "query":
                    if not args:
                        print("\n⚠️  Usage: query <your question>")
                    else:
                        self.test_query(args)

                elif cmd == "compare":
                    if not args:
                        print("\n⚠️  Usage: compare <your question>")
                    else:
                        available_profiles = ['knowledge_heavy', 'precision_critical', 'conversational', 'creative']
                        self.compare_profiles(args, available_profiles)

                elif cmd == "adjust":
                    self.adjust_profile_parameters()

                elif cmd == "export":
                    self.export_session()

                elif cmd == "history":
                    self.show_history()

                else:
                    print(f"\n❌ Unknown command: {cmd}")
                    print("Type 'help' for available commands")

            except KeyboardInterrupt:
                print("\n\n👋 Session interrupted. Type 'quit' to exit properly.")
            except EOFError:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")


async def main():
    """Main entry point for the interactive demo."""
    demo = InteractiveTuningDemo()
    await demo.run_interactive_session()


if __name__ == "__main__":
    asyncio.run(main())