# Clean Demo Guide

This guide shows you how to run the clean versions of the context manager demo that focus on **context, prompts, and LLM interactions** without technical noise.

## Available Clean Scripts

### 1. `demo_clean.py` - Step-by-Step Breakdown
Shows the complete flow in detail:
- **Context Retrieval** - Documents found and relevance scores
- **Prompt Enhancement** - Full enhanced system prompt with context
- **LLM Execution** - Structured output generation
- **Quality Metrics** - Context confidence and grounding scores

```bash
python demo_clean.py
```

**Output Focus:**
- Context retrieval details (5 documents, 0.72 confidence)
- Enhanced prompt with injected context
- Structured weather response with local insights
- Context quality metrics

### 2. `main_clean.py` - Production-Style Demo
Shows the complete example with multiple queries:
- Weather queries for San Francisco and Los Angeles
- Context-enhanced responses with comparison
- Conversation continuity across queries

```bash
python main_clean.py
```

**Output Focus:**
- Multiple structured responses
- Context adaptation for different queries
- Retrieved document details
- Provider and model information

## What You'll See

### Context Enhancement in Action
Both demos clearly show how the context manager:

1. **Retrieves relevant documents** from the knowledge base
2. **Enhances system prompts** with retrieved context
3. **Generates structured responses** using the enhanced prompts
4. **Provides quality metrics** for the context used

### Example Enhanced Prompt
```
You are a weather assistant with access to additional context information.

Retrieved Context:
- San Francisco Weather Patterns: San Francisco experiences a Mediterranean climate
  with cool, wet winters and dry summers. The city is known for its fog...

Conversation History:
No previous conversation.

Provide accurate weather information in the specified structured format.
Use the context to enhance your response with relevant local information.
```

### Example Structured Output
```
Location: San Francisco
Temperature: 63°F
Condition: sunny
Humidity: 70%
Description: During summer months in San Francisco, you may experience sunny weather...
The city is famous for the fog known as 'Karl the Fog'...

Context Enhancement:
  Documents Used: 5
  Provider: ollama
  Model: mistral
  Token Count: 459

Local Insights:
  • San Francisco is known for Karl the Fog.
```

## Key Demonstrations

### Framework-Agnostic Design
The context manager is completely separated from LangGraph - it only:
- Builds context packages
- Enhances prompts
- Tracks conversation history
- Provides quality metrics

### RAG Integration
Shows how retrieved documents are:
- Scored for relevance (0.70-0.74)
- Injected into system prompts
- Used to enhance responses with local knowledge

### Quality Metrics
Every response includes:
- **Grounding Score**: How well the response is grounded in sources
- **Relevance Score**: How relevant the context is to the query
- **Confidence Score**: Overall confidence in the response
- **Token Count**: Total tokens processed

## Requirements

Ensure you have:
- Ollama running locally (`ollama serve`)
- Required dependencies installed (`pip install -r requirements.txt`)
- Sample documents loaded (happens automatically)

## Minimal Output

The clean demos focus on the core value proposition without technical noise:
- No verbose trace logs (except minimal OpenTelemetry output)
- Clear section separators
- Focused on context → prompt → response flow
- Quality metrics prominently displayed

This demonstrates the **framework-agnostic context manager** that can enhance any AI agent system with retrieval-augmented generation, conversation history, and quality scoring.