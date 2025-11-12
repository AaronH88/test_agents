"""
Enhanced LangGraph example with comprehensive context management.

This example demonstrates how to use the context manager with LangGraph
for structured output processing, including RAG, conversation history,
provider abstraction, and observability.
"""

import os
import uuid
from typing import TypedDict, List, Optional
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, END

# Import our context manager and models
from shared import ContextManager
from shared.context_manager.adapters.langgraph import LangGraphAdapter, ContextualAgentState
from shared.utils.config import load_config
from models import WeatherResponse, TaskAnalysisResponse, PersonResponse, EnhancedWeatherResponse

# Load environment variables
load_dotenv()


def create_enhanced_weather_node(context_manager: ContextManager):
    """Create a weather processing node enhanced with context management."""

    def enhanced_weather_node(state: ContextualAgentState):
        """Process weather queries with RAG and context enhancement."""
        # Import required models at the top
        from models import ContextMetadata, EnhancedWeatherResponse

        with context_manager.observability.trace_context(
            "enhanced_weather_node",
            {
                "tenant_id": state["tenant_id"],
                "session_id": state["session_id"],
                "run_id": state["run_id"]
            }
        ) as trace:

            try:
                # Get current query
                current_query = state["messages"][-1].content

                # Build enhanced context with retrieval
                context_package = context_manager.build_context(
                    query=current_query,
                    tenant_id=state["tenant_id"],
                    session_id=state["session_id"],
                    run_id=state["run_id"]
                )

                # Get LLM from provider manager (using OpenRouter for faster responses)
                llm = context_manager.provider_manager.get_llm("ollama")
                structured_llm = llm.with_structured_output(EnhancedWeatherResponse)

                # Build enhanced system prompt with context
                system_prompt = """You are a weather assistant with access to additional context information.

                Retrieved Context:
                {context_docs}

                Conversation History:
                {conversation_summary}

                Provide accurate weather information in the specified structured format.
                Use the context to enhance your response with relevant local information.
                Include context sources and confidence scores."""

                # Format context documents
                context_docs = "\n".join([
                    f"- {doc['content'][:200]}..."
                    for doc in context_package.retrieved_documents[:3]
                ]) if context_package.retrieved_documents else "No additional context available."

                # Create conversation summary
                recent_messages = context_package.messages[-5:]  # Last 5 messages
                conversation_summary = "\n".join([
                    f"{msg.get('role', 'unknown')}: {msg.get('content', '')[:100]}..."
                    for msg in recent_messages[:-1]  # Exclude current message
                ]) if len(recent_messages) > 1 else "No previous conversation."

                # Format system prompt
                formatted_prompt = system_prompt.format(
                    context_docs=context_docs,
                    conversation_summary=conversation_summary
                )

                # Prepare messages
                messages = [HumanMessage(content=formatted_prompt)] + state["messages"]

                # Get structured response
                response = structured_llm.invoke(messages)

                # Enhance response with context metadata
                context_metadata = ContextMetadata(
                    retrieved_documents_count=len(context_package.retrieved_documents),
                    grounding_score=context_package.grounding_score,
                    relevance_score=context_package.relevance_score,
                    confidence_score=context_package.confidence_score,
                    context_id=context_package.context_id,
                    provider=context_package.provider_info.get("name", "unknown"),
                    model=context_package.provider_info.get("default_model", "unknown"),
                    token_count=context_package.token_count
                )

                # Create enhanced response with metadata
                if hasattr(response, 'context_metadata'):
                    # If it's already an enhanced response, update it
                    response = response.model_copy(update={'context_metadata': context_metadata})
                else:
                    # Create new enhanced response from basic response
                    response = EnhancedWeatherResponse(
                        **response.model_dump(),
                        context_metadata=context_metadata
                    )

                # Update conversation history
                context_manager.update_history(
                    context_package=context_package,
                    agent_response=f"Weather information for {response.location}",
                    metadata={
                        "node_type": "weather",
                        "structured_output": True,
                        "temperature": response.temperature,
                        "condition": response.condition.value
                    }
                )

                # Record metrics
                context_manager.observability.record_metric(
                    "weather_queries_processed", 1, {
                        "tenant_id": state["tenant_id"],
                        "has_context": len(context_package.retrieved_documents) > 0
                    }
                )

                # Update trace
                trace.set_attribute("temperature", response.temperature)
                trace.set_attribute("condition", response.condition.value)
                trace.set_attribute("context_docs_count", len(context_package.retrieved_documents))

                return {
                    "messages": state["messages"] + [
                        AIMessage(content=f"Enhanced weather information retrieved for {response.location}")
                    ],
                    "structured_response": response,
                    "context_package": context_package,
                    "grounding_score": context_package.grounding_score,
                    "relevance_score": context_package.relevance_score,
                    "confidence_score": context_package.confidence_score,
                    "retrieved_documents": context_package.retrieved_documents
                }

            except Exception as e:
                import traceback
                error_details = traceback.format_exc()
                print(f"ERROR in weather node: {str(e)}")
                print(f"ERROR details: {error_details}")
                context_manager.observability.log_error(f"Error in weather node: {str(e)}")
                trace.set_status("error", str(e))
                # Let the exception bubble up to see the real issue
                raise

    return enhanced_weather_node


def create_enhanced_task_node(context_manager: ContextManager):
    """Create a task analysis node enhanced with context management."""

    def enhanced_task_node(state: ContextualAgentState):
        """Process task analysis with project context and best practices."""

        with context_manager.observability.trace_context(
            "enhanced_task_node",
            {"tenant_id": state["tenant_id"], "session_id": state["session_id"]}
        ) as trace:

            try:
                current_query = state["messages"][-1].content

                # Build context with focus on project management documents
                context_package = context_manager.build_context(
                    query=current_query,
                    tenant_id=state["tenant_id"],
                    session_id=state["session_id"],
                    run_id=state["run_id"]
                )

                llm = context_manager.provider_manager.get_llm("ollama")
                structured_llm = llm.with_structured_output(TaskAnalysisResponse)

                system_prompt = """You are a project management assistant with access to best practices and templates.

                Project Context:
                {context_docs}

                Previous Project Discussions:
                {conversation_summary}

                Break down the project into specific, actionable tasks with realistic time estimates.
                Use the context to inform your recommendations and consider previous discussions."""

                # Format context
                context_docs = "\n".join([
                    f"- {doc['content'][:200]}..."
                    for doc in context_package.retrieved_documents[:3]
                ]) if context_package.retrieved_documents else "No project templates available."

                conversation_summary = "\n".join([
                    f"{msg.get('role', 'unknown')}: {msg.get('content', '')[:100]}..."
                    for msg in context_package.messages[-5:-1]
                ]) if len(context_package.messages) > 1 else "No previous discussions."

                formatted_prompt = system_prompt.format(
                    context_docs=context_docs,
                    conversation_summary=conversation_summary
                )

                messages = [HumanMessage(content=formatted_prompt)] + state["messages"]
                response = structured_llm.invoke(messages)

                # Update history
                context_manager.update_history(
                    context_package=context_package,
                    agent_response=f"Task analysis for {response.project_name} - {response.total_tasks} tasks identified",
                    metadata={
                        "node_type": "task_analysis",
                        "project_name": response.project_name,
                        "total_tasks": response.total_tasks
                    }
                )

                # Update trace
                trace.set_attribute("project_name", response.project_name)
                trace.set_attribute("total_tasks", response.total_tasks)

                return {
                    "messages": state["messages"] + [
                        AIMessage(content=f"Task analysis completed for {response.project_name}")
                    ],
                    "structured_response": response,
                    "context_package": context_package,
                    "grounding_score": context_package.grounding_score,
                    "relevance_score": context_package.relevance_score,
                    "confidence_score": context_package.confidence_score,
                    "retrieved_documents": context_package.retrieved_documents
                }

            except Exception as e:
                context_manager.observability.log_error(f"Error in task node: {str(e)}")
                trace.set_status("error", str(e))
                raise

    return enhanced_task_node


def create_enhanced_person_node(context_manager: ContextManager):
    """Create a person information node enhanced with context management."""

    def enhanced_person_node(state: ContextualAgentState):
        """Process person information queries with knowledge base integration."""

        with context_manager.observability.trace_context(
            "enhanced_person_node",
            {"tenant_id": state["tenant_id"], "session_id": state["session_id"]}
        ) as trace:

            try:
                current_query = state["messages"][-1].content

                context_package = context_manager.build_context(
                    query=current_query,
                    tenant_id=state["tenant_id"],
                    session_id=state["session_id"],
                    run_id=state["run_id"]
                )

                llm = context_manager.provider_manager.get_llm("ollama")
                structured_llm = llm.with_structured_output(PersonResponse)

                system_prompt = """You are an information assistant with access to biographical and factual data.

                Knowledge Base:
                {context_docs}

                Previous Queries:
                {conversation_summary}

                Provide factual information in the structured format. Only include verified information
                from reliable sources. Use the knowledge base to enhance accuracy."""

                context_docs = "\n".join([
                    f"- {doc['content'][:200]}..."
                    for doc in context_package.retrieved_documents[:3]
                ]) if context_package.retrieved_documents else "No biographical data available."

                conversation_summary = "\n".join([
                    f"{msg.get('role', 'unknown')}: {msg.get('content', '')[:100]}..."
                    for msg in context_package.messages[-3:-1]
                ]) if len(context_package.messages) > 1 else "No previous queries."

                formatted_prompt = system_prompt.format(
                    context_docs=context_docs,
                    conversation_summary=conversation_summary
                )

                messages = [HumanMessage(content=formatted_prompt)] + state["messages"]
                response = structured_llm.invoke(messages)

                # Update history
                context_manager.update_history(
                    context_package=context_package,
                    agent_response=f"Information retrieved for {response.name}",
                    metadata={
                        "node_type": "person_info",
                        "person_name": response.name,
                        "achievements_count": len(response.notable_achievements)
                    }
                )

                # Update trace
                trace.set_attribute("person_name", response.name)
                trace.set_attribute("achievements_count", len(response.notable_achievements))

                return {
                    "messages": state["messages"] + [
                        AIMessage(content=f"Information retrieved for {response.name}")
                    ],
                    "structured_response": response,
                    "context_package": context_package,
                    "grounding_score": context_package.grounding_score,
                    "relevance_score": context_package.relevance_score,
                    "confidence_score": context_package.confidence_score,
                    "retrieved_documents": context_package.retrieved_documents
                }

            except Exception as e:
                context_manager.observability.log_error(f"Error in person node: {str(e)}")
                trace.set_status("error", str(e))
                raise

    return enhanced_person_node


def enhanced_route_query(state: ContextualAgentState):
    """Enhanced routing with context-aware decision making."""
    user_message = state["messages"][-1].content.lower()

    # Use context to improve routing decisions
    context_package = state.get("context_package")
    if context_package and context_package.retrieved_documents:
        # Check if retrieved documents suggest a specific domain
        doc_content = " ".join([doc["content"].lower() for doc in context_package.retrieved_documents])

        # Weight routing based on context
        if any(keyword in doc_content for keyword in ["weather", "climate", "meteorology"]):
            return "weather_agent"
        elif any(keyword in doc_content for keyword in ["project", "management", "task", "planning"]):
            return "task_analysis_agent"
        elif any(keyword in doc_content for keyword in ["biography", "person", "individual"]):
            return "person_info_agent"

    # Fallback to original keyword-based routing
    if any(keyword in user_message for keyword in ["weather", "temperature", "rain", "sunny", "cloudy"]):
        return "weather_agent"
    elif any(keyword in user_message for keyword in ["task", "project", "plan", "todo", "work"]):
        return "task_analysis_agent"
    elif any(keyword in user_message for keyword in ["who is", "person", "biography", "about"]):
        return "person_info_agent"
    else:
        return "weather_agent"


def create_enhanced_graph(context_manager: ContextManager):
    """Create the enhanced LangGraph workflow with context management."""

    # Create enhanced nodes
    weather_node = create_enhanced_weather_node(context_manager)
    task_node = create_enhanced_task_node(context_manager)
    person_node = create_enhanced_person_node(context_manager)

    # Build workflow
    workflow = StateGraph(ContextualAgentState)

    workflow.add_node("weather_agent", weather_node)
    workflow.add_node("task_analysis_agent", task_node)
    workflow.add_node("person_info_agent", person_node)

    workflow.set_conditional_entry_point(enhanced_route_query)

    workflow.add_edge("weather_agent", END)
    workflow.add_edge("task_analysis_agent", END)
    workflow.add_edge("person_info_agent", END)

    return workflow.compile()


def print_enhanced_response(result):
    """Pretty print the enhanced structured response with context information."""

    print("\n" + "="*60)
    print("ENHANCED STRUCTURED OUTPUT WITH CONTEXT")
    print("="*60)

    # Print context information
    context_package = result.get("context_package")
    if context_package:
        print(f"Context ID: {context_package.context_id}")
        print(f"Tenant: {context_package.tenant_id}")
        print(f"Session: {context_package.session_id}")
        print(f"Grounding Score: {context_package.grounding_score:.2f}")
        print(f"Relevance Score: {context_package.relevance_score:.2f}")
        print(f"Confidence Score: {context_package.confidence_score:.2f}")
        print(f"Retrieved Documents: {len(context_package.retrieved_documents)}")
        print(f"Token Count: {context_package.token_count}")
        print("-" * 60)

    # Print structured response
    response = result.get("structured_response")
    if not response:
        print("No structured response generated.")
        return

    if isinstance(response, (WeatherResponse, EnhancedWeatherResponse)):
        print(f"Location: {response.location}")
        print(f"Condition: {response.condition.value}")
        print(f"Temperature: {response.temperature}°F")
        if hasattr(response, 'humidity') and response.humidity:
            print(f"Humidity: {response.humidity}%")
        print(f"Description: {response.description}")

        # Enhanced weather response extras
        if hasattr(response, 'context_metadata') and response.context_metadata:
            print("\nContext Enhancement:")
            print(f"  Documents Used: {response.context_metadata.retrieved_documents_count}")
            print(f"  Provider: {response.context_metadata.provider}")
            print(f"  Model: {response.context_metadata.model}")

    elif isinstance(response, TaskAnalysisResponse):
        print(f"Project: {response.project_name}")
        print(f"Total Tasks: {response.total_tasks}")
        print(f"Estimated Completion: {response.estimated_completion_time}")
        print("\nTasks:")
        for i, task in enumerate(response.tasks, 1):
            print(f"  {i}. {task.title} ({task.priority.value})")
            print(f"     {task.description}")
            if task.estimated_hours:
                print(f"     Estimated: {task.estimated_hours} hours")
        print("\nRecommendations:")
        for rec in response.recommendations:
            print(f"  • {rec}")

    elif isinstance(response, PersonResponse):
        print(f"Name: {response.name}")
        if response.age:
            print(f"Age: {response.age}")
        if response.occupation:
            print(f"Occupation: {response.occupation}")
        if response.location:
            print(f"Location: {response.location}")
        if response.notable_achievements:
            print("Notable Achievements:")
            for achievement in response.notable_achievements:
                print(f"  • {achievement}")

    # Print retrieved context if available
    retrieved_docs = result.get("retrieved_documents", [])
    if retrieved_docs:
        print("\n" + "-" * 60)
        print("RETRIEVED CONTEXT")
        print("-" * 60)
        for i, doc in enumerate(retrieved_docs[:3], 1):
            print(f"{i}. Score: {doc.get('score', 0.0):.2f}")
            print(f"   Content: {doc['content'][:150]}...")
            print(f"   Source: {doc.get('metadata', {}).get('source', 'unknown')}")

    print("="*60)


def setup_sample_documents(context_manager: ContextManager, tenant_id: str):
    """Add sample documents to demonstrate RAG capabilities."""

    sample_documents = [
        {
            "content": """San Francisco Weather Patterns: San Francisco experiences a Mediterranean climate
            with cool, wet winters and dry summers. The city is known for its fog, particularly during
            summer months. Average temperatures range from 50-70°F year-round. The fog typically rolls
            in from the Pacific Ocean in the afternoon and evening.""",
            "metadata": {"source": "SF Weather Guide", "type": "weather", "location": "san_francisco"}
        },
        {
            "content": """Project Management Best Practices: Effective project management involves clear
            goal setting, stakeholder communication, risk assessment, and iterative planning. Break
            large projects into smaller, manageable tasks. Estimate 20% buffer time for unexpected
            issues. Regular check-ins and progress reviews are essential for success.""",
            "metadata": {"source": "PM Handbook", "type": "project_management"}
        },
        {
            "content": """Website Redesign Process: A typical website redesign includes: 1) Requirements
            gathering and user research (2-3 weeks), 2) Information architecture and wireframing
            (1-2 weeks), 3) Visual design and prototyping (2-3 weeks), 4) Development and testing
            (4-6 weeks), 5) Content migration and launch (1 week). Total timeline: 10-15 weeks.""",
            "metadata": {"source": "Web Design Guide", "type": "project_template", "domain": "web_design"}
        },
        {
            "content": """Elon Musk Biography: Elon Musk is a business magnate and entrepreneur known for
            his leadership of companies like Tesla, SpaceX, and X (formerly Twitter). Born in South
            Africa in 1971, he co-founded PayPal, founded SpaceX in 2002, and joined Tesla Motors
            in 2004. His achievements include advancing electric vehicles, commercial space travel,
            and renewable energy.""",
            "metadata": {"source": "Business Biographies", "type": "biography", "person": "elon_musk"}
        },
        {
            "content": """Los Angeles Climate: Los Angeles has a Mediterranean climate with warm, dry
            summers and mild, wet winters. Average annual temperature is 65°F. The city experiences
            seasonal Santa Ana winds that can increase fire risk. Precipitation is low, averaging
            15 inches annually, mostly falling between November and March.""",
            "metadata": {"source": "CA Weather Data", "type": "weather", "location": "los_angeles"}
        }
    ]

    documents = [doc["content"] for doc in sample_documents]
    metadata = [doc["metadata"] for doc in sample_documents]

    doc_ids = context_manager.add_documents(
        documents=documents,
        tenant_id=tenant_id,
        metadata=metadata
    )

    print(f"Added {len(doc_ids)} sample documents for RAG demonstration.")
    return doc_ids


def main():
    """Main function to run the enhanced context-managed example."""
    print("Enhanced LangGraph + Context Manager Example")
    print("=" * 60)

    # Load configuration
    config = load_config()

    # Validate configuration
    issues = config.validate()
    if issues:
        print("Configuration issues found:")
        for issue in issues:
            print(f"  - {issue}")
        print("\nPlease check your .env file and configuration.")
        return

    # Initialize context manager
    print("Initializing context manager...")
    context_manager = ContextManager()

    # Setup sample documents for RAG
    tenant_id = config.tenant_id
    setup_sample_documents(context_manager, tenant_id)

    # Initialize LangGraph adapter
    adapter = LangGraphAdapter(context_manager)

    # Create enhanced graph
    graph = create_enhanced_graph(context_manager)

    # Test queries
    test_queries = [
        "What's the weather like in San Francisco? I'm planning a visit.",
        "I need help planning a website redesign project for my company. Can you break it down?",
        "Tell me about Elon Musk and his major accomplishments.",
        "What about the weather in Los Angeles? How does it compare to San Francisco?"
    ]

    session_id = str(uuid.uuid4())

    for i, query in enumerate(test_queries, 1):
        print(f"\n{'='*20} Query {i} {'='*20}")
        print(f"Query: {query}")
        print("-" * 60)

        try:
            # Create enhanced state
            state = adapter.create_enhanced_state(
                initial_message=query,
                tenant_id=tenant_id,
                session_id=session_id
            )

            # Execute graph
            result = graph.invoke(state)

            # Print enhanced response
            print_enhanced_response(result)

        except Exception as e:
            print(f"Error processing query: {e}")
            context_manager.observability.log_error(f"Query processing error: {str(e)}")

    # Print session summary
    print(f"\n{'='*60}")
    print("SESSION SUMMARY")
    print("="*60)

    session_info = context_manager.get_session_info(tenant_id, session_id)
    if session_info:
        print(f"Session ID: {session_id}")
        print(f"Messages: {session_info.get('message_count', 0)}")
        print(f"Total Tokens: {session_info.get('total_tokens', 0)}")
        print(f"Created: {session_info.get('created_at', 'unknown')}")
        print(f"Last Activity: {session_info.get('last_activity', 'unknown')}")

    # Print provider health
    health_status = context_manager.provider_manager.health_check()
    print("\nProvider Health:")
    for provider, healthy in health_status.items():
        status = "✅ Healthy" if healthy else "❌ Unhealthy"
        print(f"  {provider}: {status}")

    # Print metrics summary
    metrics = context_manager.observability.get_metrics_summary()
    if metrics:
        print("\nMetrics Summary:")
        for metric_name, metric_data in metrics.items():
            print(f"  {metric_name}: {metric_data.get('count', 0)} events")

    print("\nEnhanced example completed!")


if __name__ == "__main__":
    main()