# Enhanced LangGraph with Context Manager

A comprehensive enterprise-grade context management system for AI agents, demonstrated through an enhanced LangGraph example with structured output, RAG capabilities, conversation history, provider abstraction, and observability.

## 🌟 Features

### Core Context Management
- **Multi-tenant Support**: Isolated context per tenant
- **Conversation History**: Smart truncation and summarization
- **Document Retrieval (RAG)**: Vector-based semantic search
- **Provider Abstraction**: Unified interface for multiple LLM providers
- **Observability**: Comprehensive tracing, logging, and metrics

### LangGraph Integration
- **Enhanced State Management**: Context-aware agent states
- **Node Enhancement**: Automatic context injection for agent nodes
- **Quality Scoring**: Grounding, relevance, and confidence metrics
- **Error Handling**: Robust error recovery and fallback mechanisms

### Enterprise Features
- **Provider Fallback**: Automatic failover between LLM providers
- **Token Management**: Intelligent token counting and optimization
- **Session Management**: Multi-session conversation tracking
- **Performance Monitoring**: Real-time performance metrics

## 🚀 Quick Start

### Prerequisites

1. **Python 3.8+** with virtual environment
2. **Ollama** (for local models) - Install from [ollama.ai](https://ollama.ai/)
3. **Optional**: API keys for cloud providers (OpenRouter, OpenAI, Anthropic)

### Installation

1. **Clone and navigate to the example**:
   ```bash
   cd examples/langgraph/04_context_manager
   ```

2. **Install dependencies**:
   ```bash
   # Activate your virtual environment first
   source agent-testarea/bin/activate  # or your venv path

   # Install core dependencies
   pip install langchain langchain-openai langchain-community langgraph
   pip install pydantic python-dotenv

   # Install optional dependencies for enhanced features
   pip install chromadb sentence-transformers  # For advanced RAG
   pip install opentelemetry-api opentelemetry-sdk  # For observability
   ```

3. **Setup Ollama** (for local free models):
   ```bash
   # Install Ollama from https://ollama.ai/
   # Then pull a model
   ollama pull mistral
   ```

4. **Configure environment**:
   ```bash
   cp .env.example .env
   # Edit .env file with your API keys (optional for cloud providers)
   ```

### Basic Usage

```bash
python main.py
```

This will run a demonstration with:
- 4 sample queries (weather, project planning, biography, comparative weather)
- RAG-enhanced responses using sample documents
- Conversation history across queries
- Context scoring and quality metrics
- Provider health monitoring

## 📁 Project Structure

```
04_context_manager/
├── main.py                     # Enhanced LangGraph example
├── models.py                   # Pydantic models with context metadata
├── Plan.md                     # Implementation plan and architecture
├── README.md                   # This documentation
├── .env.example               # Configuration template
├── documents/                 # Sample documents for RAG
│   ├── weather_sf.md         # San Francisco weather data
│   ├── weather_la.md         # Los Angeles weather data
│   ├── project_management_guide.md
│   ├── website_redesign_template.md
│   └── tech_leaders_bio.md
└── shared/                    # Context manager package
    ├── __init__.py
    ├── context_manager/       # Core context management
    │   ├── __init__.py
    │   ├── core.py           # Main ContextManager class
    │   ├── providers.py      # LLM provider abstraction
    │   ├── retrieval.py      # Document retrieval and RAG
    │   ├── history.py        # Conversation history management
    │   ├── observability.py  # Tracing and metrics
    │   └── adapters/         # Framework integrations
    │       ├── __init__.py
    │       ├── langgraph.py  # LangGraph adapter
    │       └── langchain.py  # LangChain adapter
    └── utils/                # Shared utilities
        ├── __init__.py
        ├── config.py         # Configuration management
        └── models.py         # Shared Pydantic models
```

## 🔧 Configuration

### Environment Variables

The system uses environment variables for configuration. Copy `.env.example` to `.env` and customize:

#### Core Settings
```bash
TENANT_ID=default              # Default tenant identifier
DEBUG_MODE=false               # Enable debug logging
```

#### Provider Configuration
```bash
# Ollama (Local - Free)
OLLAMA_ENABLED=true
OLLAMA_DEFAULT_MODEL=mistral

# OpenRouter (Cloud - Affordable)
OPENROUTER_API_KEY=your_key_here
OPENROUTER_DEFAULT_MODEL=deepseek/deepseek-chat

# OpenAI (Cloud - Premium)
OPENAI_API_KEY=your_key_here
OPENAI_DEFAULT_MODEL=gpt-4o-mini
```

#### RAG Configuration
```bash
RETRIEVAL_ENABLED=true         # Enable document retrieval
CHUNK_SIZE=500                 # Document chunk size
SEMANTIC_THRESHOLD=0.7         # Relevance threshold
MAX_RETRIEVAL_RESULTS=5        # Max documents per query
```

#### History Management
```bash
MAX_MESSAGES=50                # Max messages per session
MAX_TOKENS=4000               # Max tokens per session
SESSION_TIMEOUT_HOURS=24      # Session expiration
```

### Provider Priorities

The system automatically tries providers in fallback order:
1. **OpenRouter** (if API key provided) - Cost-effective cloud models
2. **OpenAI** (if API key provided) - Premium cloud models
3. **Anthropic** (if API key provided) - Claude models
4. **Ollama** (always available) - Free local models

## 🏗️ Architecture

### Context Manager Core

The `ContextManager` class orchestrates all context-related functionality:

```python
from shared import ContextManager
from shared.utils.config import load_config

# Initialize with configuration
config = load_config()
context_manager = ContextManager()

# Build context for a query
context_package = context_manager.build_context(
    query="What's the weather in San Francisco?",
    tenant_id="user123",
    session_id="session456"
)
```

### LangGraph Integration

The `LangGraphAdapter` provides seamless integration:

```python
from shared.context_manager.adapters.langgraph import LangGraphAdapter

adapter = LangGraphAdapter(context_manager)

# Create enhanced state
state = adapter.create_enhanced_state(
    initial_message=query,
    tenant_id=tenant_id,
    session_id=session_id
)

# Enhance existing nodes
enhanced_node = adapter.enhance_node(original_node_function)
```

### Enhanced State Structure

The `ContextualAgentState` extends LangGraph's basic state:

```python
class ContextualAgentState(TypedDict):
    # Core LangGraph fields
    messages: List[BaseMessage]

    # Context management fields
    context_package: Optional[ContextPackage]
    tenant_id: str
    session_id: str
    run_id: str

    # Quality metrics
    grounding_score: float
    relevance_score: float
    confidence_score: float

    # Retrieval information
    retrieved_documents: List[Dict[str, Any]]
    retrieval_enabled: bool
```

## 🔍 Advanced Features

### Document Retrieval (RAG)

The system includes sophisticated document retrieval:

```python
# Add documents to the knowledge base
doc_ids = context_manager.add_documents(
    documents=["Document content here..."],
    tenant_id="user123",
    metadata=[{"source": "manual", "type": "guide"}]
)

# Retrieval happens automatically during context building
# with semantic similarity, keyword matching, and hybrid strategies
```

### Conversation History

Smart conversation management with:
- **Smart Truncation**: Preserves important messages
- **Automatic Summarization**: Compresses old conversations
- **Priority-based Retention**: Keeps critical messages
- **Token Management**: Respects model context limits

### Quality Metrics

Every response includes quality scores:
- **Grounding Score**: How well grounded in source documents
- **Relevance Score**: Relevance to the user query
- **Confidence Score**: Overall confidence in the response
- **Source Count**: Number of retrieved documents used

### Observability

Comprehensive monitoring with:
- **Distributed Tracing**: OpenTelemetry-compatible tracing
- **Structured Logging**: Detailed operation logs
- **Performance Metrics**: Response times, token usage, costs
- **Health Monitoring**: Provider availability and system health

## 🔄 Extending the System

### Adding New Providers

Create a new provider by extending `LLMProvider`:

```python
class CustomProvider(LLMProvider):
    def get_llm(self, model=None, **kwargs):
        # Implement your provider logic
        pass

    def get_available_models(self):
        # Return list of ModelInfo objects
        pass

    def test_connection(self):
        # Test provider connectivity
        pass

# Register with provider manager
provider_manager.register_provider("custom", CustomProvider(config))
```

### Custom Node Enhancement

Enhance any LangGraph node with context:

```python
def my_custom_node(state: ContextualAgentState):
    # Your node logic here
    return {"messages": [...], "custom_field": value}

# Enhance with context management
enhanced_node = adapter.enhance_node(
    my_custom_node,
    config=NodeConfig(
        enable_retrieval=True,
        enable_history=True,
        enable_tracing=True
    )
)
```

### Adding New Document Types

Extend the retrieval system for new document types:

```python
# Add documents with custom metadata
context_manager.add_documents(
    documents=document_texts,
    tenant_id="user123",
    metadata=[{
        "type": "api_doc",
        "version": "v1.0",
        "category": "authentication"
    }]
)
```

## 🧪 Example Outputs

### Enhanced Weather Response
```
Context ID: abc123
Tenant: user123
Session: session456
Grounding Score: 0.85
Relevance Score: 0.92
Confidence Score: 0.89
Retrieved Documents: 2
Token Count: 256

Location: San Francisco
Condition: foggy
Temperature: 62°F
Humidity: 78%
Description: Cool and foggy with afternoon clearing

Context Enhancement:
  Documents Used: 2
  Provider: ollama
  Model: mistral

RETRIEVED CONTEXT
1. Score: 0.91
   Content: San Francisco experiences a Mediterranean climate with cool, wet winters and dry summers. The city is known for its fog...
   Source: SF Weather Guide
```

### Session Summary
```
SESSION SUMMARY
Session ID: session456
Messages: 8
Total Tokens: 1,247
Created: 2024-01-15T10:30:00Z
Last Activity: 2024-01-15T10:45:00Z

Provider Health:
  ollama: ✅ Healthy
  openrouter: ✅ Healthy

Metrics Summary:
  weather_queries_processed: 2 events
  context_packages_built: 4 events
  agent_interactions: 4 events
```

## 🚨 Troubleshooting

### Common Issues

#### "No providers available"
- **Cause**: No LLM providers configured or healthy
- **Solution**: Install Ollama and pull a model, or add API keys for cloud providers

#### "ChromaDB initialization failed"
- **Cause**: ChromaDB not installed or permissions issue
- **Solution**: `pip install chromadb` or check directory permissions

#### "Import errors"
- **Cause**: Missing dependencies
- **Solution**: Install required packages: `pip install langchain langchain-openai langgraph pydantic`

#### "Retrieval not working"
- **Cause**: No documents added or retrieval disabled
- **Solution**: Ensure `RETRIEVAL_ENABLED=true` and documents are added

### Debug Mode

Enable detailed logging:
```bash
# In .env file
DEBUG_MODE=true
LOG_LEVEL=DEBUG
```

### Health Check

Check system health:
```python
# Get overall system status
health = context_manager.observability.get_health_status()
provider_health = context_manager.provider_manager.health_check()
metrics = context_manager.observability.get_metrics_summary()
```

## 📊 Performance Considerations

### Optimization Tips

1. **Provider Selection**: Use local Ollama for development, cloud providers for production
2. **Document Chunking**: Adjust `CHUNK_SIZE` based on your document types
3. **Retrieval Limits**: Set appropriate `MAX_RETRIEVAL_RESULTS` for your use case
4. **Session Management**: Configure `SESSION_TIMEOUT_HOURS` based on usage patterns
5. **Token Limits**: Adjust `MAX_TOKENS` based on model context windows

### Scaling Considerations

- **Multi-tenancy**: The system supports multiple tenants with data isolation
- **Session Limits**: Configure `MAX_SESSIONS_PER_TENANT` to prevent memory issues
- **Document Limits**: Monitor vector store size and implement archival strategies
- **Provider Limits**: Use multiple providers to distribute load and avoid rate limits

## 🔒 Security and Privacy

### Data Isolation
- **Tenant Separation**: All data is isolated by tenant ID
- **Session Isolation**: Conversations are isolated by session
- **Provider Isolation**: API keys are managed securely per provider

### Privacy Considerations
- **Local Processing**: Use Ollama for complete data privacy
- **Data Retention**: Configure appropriate session timeouts
- **Logging**: Avoid logging sensitive information in production

## 🤝 Contributing

This example demonstrates a production-ready context management system. The `shared/` folder can be:

1. **Copied** to other projects as-is
2. **Extended** with additional features
3. **Extracted** into a standalone Python package
4. **Customized** for specific use cases

### Development Setup

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Update documentation
5. Submit a pull request

## 📜 License

This example is part of the larger AI agent examples repository. Refer to the main repository's license for usage terms.

## 🙏 Acknowledgments

- **LangGraph**: For the excellent graph-based agent framework
- **LangChain**: For the comprehensive AI application toolkit
- **ChromaDB**: For vector storage capabilities
- **OpenTelemetry**: For observability standards
- **Pydantic**: For data validation and modeling

## 📞 Support

For questions or issues:

1. Check the troubleshooting section above
2. Review the Plan.md file for architecture details
3. Examine the example code for implementation patterns
4. Refer to the main repository for additional examples

---

## 🎯 Next Steps

After exploring this example, consider:

1. **Adapt** the context manager for your specific use case
2. **Extend** with additional providers or retrieval strategies
3. **Integrate** with your existing LangGraph or LangChain applications
4. **Scale** with enterprise features like authentication and authorization
5. **Monitor** with production observability tools

This example provides a solid foundation for building enterprise-grade AI agents with comprehensive context management. The modular design allows you to adopt individual components or the entire system based on your needs.