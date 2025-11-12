#!/usr/bin/env python3
"""
Debug script to examine document retrieval and chunking.
"""

import sys
from pathlib import Path

# Add the shared directory to the path
sys.path.append(str(Path(__file__).parent))

from shared.context_manager.core import ContextManager
from shared.utils.tuning_profiles import get_profile

def debug_retrieval():
    """Debug retrieval to see what's happening with duplicates."""

    # Load the knowledge_heavy profile
    profile = get_profile("knowledge_heavy")
    cm = ContextManager(config=None, tuning_profile=profile)

    # Use the same sample documents as the demo
    sample_documents = [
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
        }
    ]

    documents = [doc["content"] for doc in sample_documents]
    metadata = [doc["metadata"] for doc in sample_documents]

    print(f"Adding {len(documents)} documents...")
    cm.add_documents(
        documents=documents,
        tenant_id="debug_tenant",
        metadata=metadata
    )

    # Test retrieval with financial query like in the demo
    query = "What are the key principles and best practices for financial risk management in modern organizations?"
    print(f"\\nTesting retrieval with query: '{query}'")

    context_package = cm.build_context(
        query=query,
        tenant_id="debug_tenant",
        generate_response=True  # Generate response to see context sections
    )

    print(f"\\nRetrieved {len(context_package.retrieved_documents)} documents:")

    for i, doc in enumerate(context_package.retrieved_documents, 1):
        print(f"\\n{i}. Score: {doc['score']:.3f}")
        print(f"   Source: {doc['metadata'].get('source', 'Unknown')}")
        print(f"   Chunk ID: {doc['chunk_id']}")
        print(f"   Content: {doc['content'][:100]}...")

    print(f"\\nContext sections: {len(context_package.context_sections)}")
    for i, section in enumerate(context_package.context_sections, 1):
        print(f"\\n{i}. {section[:100]}...")

if __name__ == "__main__":
    debug_retrieval()