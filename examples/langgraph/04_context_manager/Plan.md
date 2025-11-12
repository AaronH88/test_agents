# Context Manager Implementation Plan

## Overview
Create a comprehensive, framework-agnostic context manager with enterprise features, demonstrated through a new LangGraph example that extends the structured output pattern.

## Project Structure
```
examples/langgraph/
└── 04_context_manager/             # NEW: Self-contained example with context manager
    ├── main.py                     # Enhanced structured output with context
    ├── models.py                   # Extended Pydantic models
    ├── tools.py                    # Enhanced tools with context
    ├── documents/                  # Sample documents for RAG
    ├── shared/                     # Context manager package (within example)
    │   ├── __init__.py
    │   ├── context_manager/        # Main context manager package
    │   │   ├── __init__.py
    │   │   ├── core.py             # Core ContextManager class
    │   │   ├── providers.py        # LLM provider abstractions
    │   │   ├── retrieval.py        # Document retrieval & RAG
    │   │   ├── history.py          # Conversation history management
    │   │   ├── observability.py    # Tracing and metrics
    │   │   └── adapters/           # Framework adapters
    │   │       ├── __init__.py
    │   │       ├── langgraph.py    # LangGraph integration
    │   │       └── langchain.py    # LangChain integration
    │   └── utils/                  # Common utilities
    │       ├── __init__.py
    │       ├── config.py           # Environment configuration
    │       └── models.py           # Shared Pydantic models
    ├── README.md                   # Comprehensive documentation
    ├── Plan.md                     # This implementation plan
    └── .env.example                # Environment configuration
```

## Core Context Manager Features

### 1. Context Manager Core (`shared/context_manager/core.py`)
- **ContextManager** class with enterprise features
- **Multi-tenant support** with tenant isolation
- **Context scoring** and quality metrics
- **Plugin architecture** for extensibility
- **Async/sync support** for different use cases

### 2. Provider Abstraction (`shared/context_manager/providers.py`)
- **Unified LLM interface** supporting:
  - OpenRouter (multiple models)
  - Local Ollama
  - OpenAI direct
  - Anthropic Claude
- **Automatic fallback chains** with cost optimization
- **Model capability detection** (supports tools, structured output, etc.)
- **Token usage tracking** and cost monitoring

### 3. Document Retrieval (`shared/context_manager/retrieval.py`)
- **Vector store integration** (ChromaDB for local, configurable)
- **Multiple retrieval strategies**:
  - Semantic similarity
  - Keyword matching
  - Hybrid approach
- **Document chunking** and preprocessing
- **Retrieval quality scoring**

### 4. Conversation History (`shared/context_manager/history.py`)
- **Smart truncation** with token limits
- **Automatic summarization** for long conversations
- **Context window optimization**
- **Message importance scoring**
- **Session management** across multiple interactions

### 5. Observability (`shared/context_manager/observability.py`)
- **OpenTelemetry integration** for tracing
- **Structured logging** with correlation IDs
- **Performance metrics** collection
- **Cost tracking** per tenant/session
- **Debug mode** with detailed execution traces

## Framework Adapters

### LangGraph Adapter (`shared/context_manager/adapters/langgraph.py`)
- **State enhancement**: Inject context into AgentState
- **Node wrappers**: Automatic context injection for agent nodes
- **Graph monitoring**: Track execution flow and performance
- **Error handling**: Context-aware error recovery

### LangChain Adapter (`shared/context_manager/adapters/langchain.py`)
- **Chain enhancement**: Add context to existing chains
- **Memory integration**: Replace simple memory with context manager
- **Tool augmentation**: Context-aware tool execution

## Example Implementation (04_context_manager)

### Enhanced Models
- Extend existing Pydantic models with context metadata
- Add retrieval source tracking
- Include confidence scores and grounding metrics

### Context-Enhanced Agents
- Weather agent with location-specific document retrieval
- Task analysis with project document context
- Person info with knowledge base integration

### Advanced Features Demo
- Multi-document RAG queries
- Context switching between different knowledge domains
- Observability dashboard integration
- A/B testing different retrieval strategies

## Implementation Steps

### Phase 1: Core Infrastructure
1. **Create 04_context_manager directory structure**
2. **Set up shared package within example**
3. **Implement ContextManager core class**
4. **Create provider abstraction layer**
5. **Add basic observability**

### Phase 2: Retrieval & History
6. **Implement document retrieval system**
7. **Add conversation history management**
8. **Create vector store integration**
9. **Add context scoring mechanisms**

### Phase 3: Framework Integration
10. **Build LangGraph adapter**
11. **Create LangChain adapter**
12. **Add state enhancement utilities**
13. **Implement node/chain wrappers**

### Phase 4: Example Implementation
14. **Create main.py based on 01_structured_output_openrouter**
15. **Extend structured output pattern with context**
16. **Add sample documents for RAG**
17. **Implement enhanced agent nodes**

### Phase 5: Documentation & Testing
18. **Write comprehensive README.md**
19. **Save implementation plan as Plan.md**
20. **Add usage examples and configuration guides**
21. **Add error handling and edge cases**

## Key Design Principles

1. **Self-Contained**: Everything needed is within the example folder
2. **Framework Agnostic**: Core context manager works independently
3. **Adapter Pattern**: Framework-specific integration through adapters
4. **Backwards Compatible**: Design patterns match existing examples
5. **Enterprise Ready**: Multi-tenant, observable, and scalable
6. **Developer Friendly**: Clear APIs and comprehensive documentation
7. **Reusable**: Shared folder can be copied to other projects

## Success Criteria

- ✅ Context manager works across LangGraph and LangChain
- ✅ RAG integration improves response quality
- ✅ Observability provides actionable insights
- ✅ Provider abstraction simplifies LLM switching
- ✅ Example demonstrates real-world usage patterns
- ✅ Architecture supports future framework additions
- ✅ Self-contained design enables easy reuse

## Migration Path for Other Projects

The `shared/` folder within this example can be:
1. **Copied directly** to other projects
2. **Extracted to a pip package** for wider distribution
3. **Used as reference** for implementing similar patterns
4. **Extended** with project-specific adapters

This approach keeps the example self-contained while providing a clear path for the context manager to evolve into a standalone package when ready.