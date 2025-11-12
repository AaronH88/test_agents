# Context Manager Execution Flow Diagrams

## Enhanced LangGraph Agent Execution Flow

This sequence diagram shows how the context manager integrates with LangGraph to provide enhanced context-aware agent capabilities.

```mermaid
sequenceDiagram
    participant User
    participant Main as main.py
    participant LGA as LangGraphAdapter
    participant CM as ContextManager
    participant PM as ProviderManager
    participant RE as RetrievalEngine
    participant HM as HistoryManager
    participant OM as ObservabilityManager
    participant Graph as LangGraph
    participant Node as Enhanced Node
    participant LLM as LLM Provider

    %% Initialization Phase
    User->>Main: python main.py
    Main->>CM: ContextManager()
    CM->>PM: create_default_manager()
    CM->>RE: RetrievalEngine()
    CM->>HM: HistoryManager()
    CM->>OM: ObservabilityManager()

    Main->>CM: setup_sample_documents()
    CM->>RE: add_documents(docs, metadata)
    RE-->>CM: document_ids

    Main->>LGA: LangGraphAdapter(context_manager)
    Main->>Graph: create_enhanced_graph(context_manager)

    %% Query Processing Loop
    loop For each test query
        Main->>LGA: create_enhanced_state(query, tenant_id, session_id)
        LGA-->>Main: ContextualAgentState

        Main->>Graph: invoke(state)

        %% Router Decision
        Graph->>Graph: enhanced_route_query(state)
        Graph-->>Node: route to appropriate node (weather/task/person)

        %% Enhanced Node Execution
        Node->>OM: trace_context("node_name", metadata)
        OM-->>Node: trace span

        Node->>CM: build_context(query, tenant_id, session_id, run_id)

        %% Context Building Process
        CM->>OM: trace_context("build_context", metadata)
        CM->>HM: get_history(tenant_id, session_id)
        HM-->>CM: conversation_messages[]

        CM->>RE: retrieve(query, tenant_id, max_results, threshold)
        RE->>RE: semantic_search(query)
        RE->>RE: keyword_search(query)
        RE->>RE: hybrid_ranking()
        RE-->>CM: retrieved_documents[]

        CM->>PM: get_provider_info(provider_name)
        PM-->>CM: provider_info{}

        CM->>CM: calculate_quality_scores()
        CM->>CM: estimate_token_count()
        CM-->>Node: ContextPackage

        %% LLM Interaction
        Node->>PM: get_llm(provider_name)
        PM-->>Node: llm_instance

        Node->>Node: format_enhanced_prompt(context_docs, history)
        Node->>LLM: invoke(enhanced_messages)
        LLM-->>Node: structured_response

        %% Response Enhancement
        Node->>Node: enhance_response_with_metadata()

        %% History Update
        Node->>CM: update_history(context_package, response, metadata)
        CM->>HM: add_message(tenant_id, session_id, message)
        CM->>OM: record_metric("agent_interactions", 1)

        %% Observability
        Node->>OM: set_attributes(response_data)
        Node->>OM: record_metric("queries_processed", 1)

        Node-->>Graph: enhanced_state_with_response
        Graph-->>Main: final_result

        Main->>Main: print_enhanced_response(result)
    end

    %% Session Summary
    Main->>CM: get_session_info(tenant_id, session_id)
    CM->>HM: get_session_info()
    HM-->>Main: session_summary

    Main->>PM: health_check()
    PM-->>Main: provider_health_status

    Main->>OM: get_metrics_summary()
    OM-->>Main: metrics_data
```

## Context Manager Core Architecture

This diagram shows the internal architecture and data flow within the context manager itself.

```mermaid
graph TB
    subgraph "Context Manager Core"
        CM[ContextManager]
        CP[ContextPackage]
        CC[ContextConfig]
    end

    subgraph "Provider Management"
        PM[ProviderManager]
        OP[OllamaProvider]
        ORP[OpenRouterProvider]
        OAP[OpenAIProvider]
        AP[AnthropicProvider]
    end

    subgraph "Retrieval System"
        RE[RetrievalEngine]
        VS[Vector Store<br/>ChromaDB]
        EM[Embedding Model<br/>SentenceTransformers]
        SS[Search Strategies]
    end

    subgraph "History Management"
        HM[HistoryManager]
        ST[Smart Truncation]
        MS[Message Storage]
        SS2[Session Storage]
    end

    subgraph "Observability"
        OM[ObservabilityManager]
        TR[Tracing<br/>OpenTelemetry]
        ME[Metrics]
        LO[Logging]
    end

    subgraph "Framework Adapters"
        LGA[LangGraphAdapter]
        LCA[LangChainAdapter]
        CAS[ContextualAgentState]
    end

    %% Core Connections
    CM --> PM
    CM --> RE
    CM --> HM
    CM --> OM
    CM --> CP
    CC --> CM

    %% Provider Connections
    PM --> OP
    PM --> ORP
    PM --> OAP
    PM --> AP

    %% Retrieval Connections
    RE --> VS
    RE --> EM
    RE --> SS

    %% History Connections
    HM --> ST
    HM --> MS
    HM --> SS2

    %% Observability Connections
    OM --> TR
    OM --> ME
    OM --> LO

    %% Adapter Connections
    LGA --> CM
    LCA --> CM
    LGA --> CAS

    %% Data Flow
    CM -.->|builds| CP
    CP -.->|contains| RE
    CP -.->|contains| HM
    CP -.->|metadata| OM
```

## Quality Scoring and Context Enhancement Flow

This diagram shows how the context manager calculates quality scores and enhances responses.

```mermaid
flowchart TD
    Q[User Query] --> CM[Context Manager]

    CM --> BC[build_context]

    BC --> GH[Get History]
    BC --> RD[Retrieve Documents]
    BC --> GP[Get Provider Info]

    subgraph "Quality Scoring"
        RD --> GS[Calculate Grounding Score]
        GH --> RS[Calculate Relevance Score]
        GS --> CS[Calculate Confidence Score]
        RS --> CS
    end

    subgraph "Context Package Assembly"
        CS --> CP[ContextPackage]
        GH --> CP
        RD --> CP
        GP --> CP
    end

    CP --> EN[Enhanced Node]

    subgraph "LLM Enhancement"
        EN --> FP[Format Enhanced Prompt]
        FP --> IC[Include Context Docs]
        IC --> IH[Include History Summary]
        IH --> EP[Enhanced Prompt]
    end

    EP --> LLM[LLM Provider]
    LLM --> SR[Structured Response]

    subgraph "Response Enhancement"
        SR --> AM[Add Metadata]
        CP --> AM
        AM --> ER[Enhanced Response]
    end

    ER --> UH[Update History]
    ER --> RM[Record Metrics]
    ER --> UT[Update Trace]

    ER --> USER[Return to User]

    %% Styling
    classDef contextManager fill:#e1f5fe
    classDef qualityScoring fill:#f3e5f5
    classDef llmProcess fill:#e8f5e8
    classDef enhancement fill:#fff3e0

    class CM,BC,CP contextManager
    class GS,RS,CS qualityScoring
    class FP,IC,IH,EP,LLM,SR llmProcess
    class AM,ER,UH,RM,UT enhancement
```

## Multi-Tenant and Session Management

This diagram illustrates how the context manager handles multi-tenancy and session isolation.

```mermaid
graph TB
    subgraph "Multi-Tenant Architecture"
        TM[Tenant Manager]

        subgraph "Tenant A"
            TA[tenant_id: company_a]
            SA1[Session 1]
            SA2[Session 2]
            DA[Documents A]
            HA[History A]
        end

        subgraph "Tenant B"
            TB[tenant_id: company_b]
            SB1[Session 1]
            SB2[Session 2]
            DB[Documents B]
            HB[History B]
        end

        subgraph "Default Tenant"
            TD[tenant_id: default]
            SD1[Session 1]
            SD2[Session 2]
            DD[Documents Default]
            HD[History Default]
        end
    end

    subgraph "Shared Infrastructure"
        VS[Vector Store<br/>with Tenant Isolation]
        PM[Provider Manager<br/>Shared Across Tenants]
        OM[Observability<br/>with Tenant Tags]
    end

    %% Connections
    TA --> SA1
    TA --> SA2
    TA --> DA
    TA --> HA

    TB --> SB1
    TB --> SB2
    TB --> DB
    TB --> HB

    TD --> SD1
    TD --> SD2
    TD --> DD
    TD --> HD

    %% Shared connections
    TA -.-> VS
    TB -.-> VS
    TD -.-> VS

    TA -.-> PM
    TB -.-> PM
    TD -.-> PM

    TA -.-> OM
    TB -.-> OM
    TD -.-> OM

    %% Isolation barriers
    TA -.- |Isolated| TB
    TB -.- |Isolated| TD
    TD -.- |Isolated| TA
```

## Key Integration Points Summary

### 1. **Context Manager → LLM Integration**
- **Location**: `main.py` lines 54-93
- **Method**: `context_manager.provider_manager.get_llm("ollama")`
- **Enhancement**: Context data woven into prompts before LLM calls

### 2. **LangGraph State Enhancement**
- **Location**: `shared/context_manager/adapters/langgraph.py`
- **Method**: `ContextualAgentState` extends base LangGraph state
- **Features**: Adds context package, quality scores, retrieval data

### 3. **Framework Abstraction**
- **Design**: Adapter pattern allows use with any framework
- **Current**: LangGraph and LangChain adapters implemented
- **Future**: AWS Strands, AutoGen, or custom frameworks

### 4. **Enterprise Features**
- **Multi-tenancy**: Complete data isolation per tenant
- **Observability**: OpenTelemetry tracing, metrics, logging
- **Quality Scoring**: Grounding, relevance, confidence metrics
- **Provider Fallback**: Automatic failover between LLM providers
- **RAG Integration**: Semantic search with multiple strategies