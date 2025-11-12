1. Framework Integration
The Context Manager must expose a Framework Adapter interface that allows connection to multiple agent frameworks (e.g., LangChain, LangGraph).


The Context Manager must allow framework adapters to be swapped or replaced at build or deployment time, without requiring modifications to the core system.


The Context Manager must provide lifecycle hooks (before/after retrieval, compression, and delivery).


The Context Manager must propagate cancellations and streaming signals between itself and the host framework.


The Context Manager must support capability discovery from adapters (e.g., tool calling, streaming, function schema).


The Context Manager must log adapter events through its observability system (OTEL).



2. LLM Provider Abstraction
The Context Manager must be LLM-agnostic and able to integrate with multiple model providers (Anthropic, OpenAI, etc.) via a unified Provider interface.


The Context Manager must provide a tokenization, embedding, and completion interface (tokenize, embed, complete).


The Context Manager must track input and output token counts for cost and performance metrics.


The Context Manager must allow temperature, top-p, and JSON-mode parameters to be set per request or tenant.


The Context Manager must enforce rate limiting and retry logic for provider API calls.


The Context Manager must provide cost estimation per model based on provider pricing.


The Context Manager must allow per-tenant model configuration and override of provider selections.



3. Retrieval and Data Source Connectors
The Context Manager must provide a Retriever interface with search, similar, and fetch methods.


The Context Manager must support Postgres as the initial data source for lexical retrieval.


The Context Manager must optionally use pgvector for vector-based similarity search.


The Context Manager must support hybrid retrieval (lexical + vector) through a unified interface.


The Context Manager must allow additional vector databases (e.g., Pinecone, Qdrant, Weaviate) to be added through adapters.


The Context Manager must support metadata filtering and field mapping (e.g., tags, created_at, author).


The Context Manager must enforce tenant_id and policy-tag filters on all retrieval operations.


The Context Manager must support an optional re-ranking step using a pluggable Reranker interface.


The Context Manager must support hybrid and ranked retrieval under configurable latency and token budgets.



4. File Ingestion
The Context Manager must allow file ingestion from supported formats: PDF, DOC/DOCX, TXT, and Markdown.


The Context Manager must provide a File Ingestor interface that converts uploaded files into retrievable document chunks.


The Context Manager must chunk text structurally (headings), windowed, or semantically, depending on content.


The Context Manager must extract metadata (language, authorship, file type, timestamps) during ingestion.


The Context Manager must support deduplication of identical or near-duplicate documents via hashing.


The Context Manager must allow optional PII detection and redaction during ingestion.


The Context Manager must support a single ingestion mode — Inline ingestion, where uploaded content is available for the current request only.


The Context Manager must maintain provenance data (e.g., file path, page, or row number) for all chunks.


The Context Manager must compute and store file digests and hashes to preserve data integrity.



5. Context Planning, Compression, and Assembly
The Context Manager must provide a Planner interface to allocate retrieval sources and token budgets.


The Context Manager must implement a Compressor that reduces document content to fit within token and latency budgets.


The Context Manager must implement an Assembler that merges summaries, snippets, and citations into a final context package.


The Context Manager must support both extractive summarization (MVP) and abstractive summarization (future).


The Context Manager must compute and return a grounding score representing source coverage and citation density.


The Context Manager must allow configurable behavior when the grounding score is below threshold (expand retrieval, ask clarification, or proceed with low-confidence flag).


The Context Manager must produce a ContextPackage object containing messages, attachments, summary, citations, and policy flags.


The Context Manager must enforce token and latency budgets, truncating gracefully when exceeded.


The Context Manager must include source citations and confidence metadata in each context package.



6. Memory and Session Management
The Context Manager must maintain a working set for temporary per-run data.


The Context Manager must support short-term conversation memory with summarization to manage token growth.


The Context Manager must optionally maintain long-term memory via embeddings in a vector or key-value store.


The Context Manager must implement TTL, eviction, and snapshot policies for all memory layers.


The Context Manager must allow replay of past runs from stored snapshots.



7. Multi-Tenancy and Configuration
The Context Manager must support multiple tenants, each with isolated data, configs, and metrics.


The Context Manager must load tenant configuration from YAML or database records.


The Context Manager must integrate with Vault to retrieve secrets (API keys, DSNs, tokens).


The Context Manager must allow per-tenant quotas for tokens, costs, and latency.


The Context Manager must allow tenant-level policy customization, including reranker enablement and grounding rules.


The Context Manager must support runtime overrides of configuration via headers or parameters.


The Context Manager must validate tenant authorization on all API calls.



8. Security and Guardrails
The Context Manager must enforce a prompt hierarchy (system > context > user) to prevent instruction injection.


The Context Manager must implement PII detection and redaction policies configurable per tenant.


The Context Manager must tag data with residency and policy metadata and enforce these during retrieval and LLM calls.


The Context Manager must produce a detailed audit trail of all ingestion, retrieval, and delivery events.


The Context Manager must support a policy plug-in interface for external compliance or governance modules.


The Context Manager must perform input validation and MIME type checks on uploaded files.


The Context Manager must enforce size limits (e.g., max file size 50 MB per upload).



9. Observability and Evaluation
The Context Manager must emit OpenTelemetry traces for all major phases (ingest, retrieve, rerank, compress, assemble, deliver).


The Context Manager must record metrics for latency (p50/p95), token counts, retrieval hit rates, reranker lift, cost, and grounding scores.


The Context Manager must store trace artifacts (selected documents, scores, truncation info) for debugging.


The Context Manager must provide an offline evaluation harness to test accuracy, hallucination rate, and agent completion rate.


The Context Manager must support cost tracking per tenant and per request for billing and quota enforcement.


The Context Manager must integrate with existing OTEL/Prometheus exporters.



10. API Layer
The Context Manager must provide a FastAPI-based HTTP interface.


The Context Manager must expose an /v1/ingest/file endpoint to upload files for ingestion.


The Context Manager must expose an /v1/context/build endpoint to construct and return a context package.


The Context Manager must expose tenant configuration endpoints (GET/PUT /v1/tenants/{id}/config).


The Context Manager must expose a trace retrieval endpoint (GET /v1/runs/{run_id}/trace).


The Context Manager must validate tenant identity and quotas on each API call.


The Context Manager must return structured metrics and trace IDs with every response.



11. Reranker Plug-In
The Context Manager must define a Reranker interface for document re-ordering based on relevance.


The Context Manager must include a No-Operation Reranker as the default implementation.


The Context Manager must allow activation of custom rerankers (e.g., cross-encoder) through configuration.


The Context Manager must record reranker latency and performance metrics when enabled.



12. Grounding and Quality Control
The Context Manager must compute a grounding score for each assembled context package.


The Context Manager must log grounding scores in OTEL traces.


The Context Manager must allow configuration of thresholds and responses to low-grounding situations.


The Context Manager must mark low-confidence responses with explicit policy flags or tags.



13. Extensibility and Configuration Management
The Context Manager must support plug-in registration for retrievers, rerankers, compressors, and policy modules.


The Context Manager must load default configurations from static YAML files and allow runtime overrides.


The Context Manager must support per-tenant feature flags (e.g., reranker on/off, pgvector enabled).


The Context Manager must allow hot reload of configuration without downtime.


The Context Manager must validate configuration structure and defaults at startup.



14. Performance and Reliability
The Context Manager must aim for aprox p95 < 1200 ms retrieval latency and < 2.5 s total context assembly time.


The Context Manager must support asynchronous I/O and parallel retrieval to reduce latency.


The Context Manager must implement retry and back-off strategies for external service calls.


The Context Manager must degrade gracefully when some data sources or models are unavailable.


The Context Manager must provide semantic caching for repeated queries to reduce cost and latency.


The Context Manager must maintain idempotency of runs via unique run_id identifiers.


The Context Manager must ensure horizontal scalability across multiple workers.



15. Quality Metrics
The Context Manager must track and expose answer accuracy over evaluation datasets.


The Context Manager must track hallucination rates using citation coverage.


The Context Manager must measure agent completion rate and report failures.


The Context Manager must expose these metrics via API endpoints or monitoring dashboards.


```mermaid
%% 1 High level component and data flow
flowchart LR
  subgraph Client_Agent
    A[Agent Framework LangChain and LangGraph later]
  end

  subgraph CM[Context Manager]
    B[Framework Adapter]
    C[Planner]
    D[Retrievers Postgres and pgvector]
    E[Reranker plugin NoOp by default]
    F[Compressor extractive now abstractive later]
    G[Assembler to ContextPackage]
    H[Policy Guardrails PII residency prompt hierarchy]
    I[LLM Provider Adapter OpenRouter now on prem later]
    J[Observability OTEL traces metrics cost]
  end

  subgraph Data
    K[(Postgres for lexical and metadata)]
    L[(pgvector for similarity)]
    M[(File Uploads PDF DOCX TXT MD)]
    V[(Vault for secrets)]
  end

  A -->|need context| B --> C
  C --> H
  C --> D
  D -->|docs| E -->|docs ranked| F -->|sections| G -->|context| B
  D --> J
  F --> J
  G --> J
  I --> J

  D -->|SQL BM25| K
  D -->|similarity| L
  B <-->|deliver context| A
  V -.-> I
  V -.-> D
  M --> D
```

```mermaid
%% 2 Request lifecycle Sequence with low grounding branch
sequenceDiagram
  autonumber
  participant Agent as Agent LangChain
  participant Adapter as Framework Adapter
  participant Planner as Planner
  participant Policy as Guardrails
  participant Ret as Retrievers PG pgvector
  participant Rank as Reranker NoOp default
  participant Comp as Compressor
  participant Asm as Assembler
  participant OTEL as OTEL

  Agent->>Adapter: Request context query run_id tenant_id
  Adapter->>Planner: plan request tenant_cfg
  Planner->>Policy: enforce policies tenant_id
  Planner->>Ret: retrieve query k filters
  Ret-->>Planner: docs and scores
  alt reranker enabled
    Planner->>Rank: rerank query docs k
    Rank-->>Planner: reranked docs
  else
    Note over Planner: Skip rerank NoOp
  end
  Planner->>Comp: compress docs target_tokens mode extractive
  Comp-->>Planner: sections and citations
  Planner->>Asm: assemble sections budget
  Asm-->>Planner: ContextPackage and grounding_score
  Planner->>OTEL: trace metrics artifacts

  alt grounding_score below threshold
    Planner->>Ret: expand retrieval delta_k
    Ret-->>Planner: more docs
    Planner->>Comp: recompress
    Comp-->>Planner: updated sections
    Planner->>Asm: reassemble
    Asm-->>Planner: updated package and score
  end

  Planner-->>Adapter: ContextPackage
  Adapter-->>Agent: deliver context messages citations flags
```


```mermaid
%% 3 Core SPIs Class Diagram
classDiagram
  class FrameworkAdapter {
    +deliver_context(run_id: str, context_pkg: dict) void
    +get_conversation(run_id: str) list~dict~
    +emit_event(run_id: str, event: dict) void
    +capabilities: dict
  }

  class LLMProvider {
    +tokenize(msg_or_text) int
    +embed(texts: list~str~, model: str) list~list~float~~
    +complete(messages, model: str, tools, stream, params) any
    +price(model: str) dict
  }

  class Retriever {
    +search(query: str, filters: dict, k: int, hybrid: bool) list~Doc~
    +similar(text_or_emb, k: int, filters: dict) list~Doc~
    +fetch(ids: list~str~) list~Doc~
  }

  class Reranker {
    +rerank(query: str, docs: list~Doc~, k: int) list~Doc~
  }

  class FileIngestor {
    +ingest(file_bytes: bytes, filename: str, meta: dict) list~Doc~
  }

  class Planner {
    +plan(request: dict, tenant_cfg: dict, metrics: dict) Plan
    +plan_and_build(request: dict, tenant_cfg: dict) dict
  }

  class Compressor {
    +compress(docs: list~Doc~, target_tokens: int, mode: str) dict
  }

  class Assembler {
    +assemble(sections: dict, budget: dict) tuple~dict, float~
  }

  class Doc {
    +id: str
    +text: str
    +uri: str
    +source: str
    +created_at: str?
    +author: str?
    +tags: list~str~
    +policy_tags: list~str~
    +embedding: list~float~?
    +meta: dict
  }

  FrameworkAdapter --> Planner
  Planner --> Retriever
  Planner --> Reranker
  Planner --> Compressor
  Planner --> Assembler
  Planner --> LLMProvider
  FileIngestor --> Retriever : produces Docs
```


```mermaid
%% 4 Ingestion policy and processing State Diagram inline only
stateDiagram-v2
  [*] --> ReceivedUpload
  ReceivedUpload --> TypeChecked : MIME and extension allowlist
  TypeChecked --> Rejected : invalid type or size
  TypeChecked --> Parsed : PDF DOCX TXT MD adapters
  Parsed --> Chunked : structural or semantic or windowed
  Chunked --> Enriched : metadata language dedup hash
  Enriched --> PII_Scan : optional detect or redact
  PII_Scan --> InlineOnly : enforce sensitive inline only
  InlineOnly --> AvailableForRun : add chunks to working set
  AvailableForRun --> [*]
```


```mermaid
%% 5 Tenant config data model ER Diagram
erDiagram
  TENANT ||--o{ RUN : has
  TENANT ||--o{ CONFIG : uses
  CONFIG }o--|| VAULTSECRET : references
  RUN ||--o{ CONTEXTPKG : produces
  CONTEXTPKG ||--o{ CITATION : includes
  TENANT ||--o{ DOC : mayUpload
  DOC ||--o{ CHUNK : splitsInto

  TENANT {
    string id PK
    string name
  }
  CONFIG {
    string id PK
    string tenant_id FK
    jsonb provider_models
    jsonb retrieval
    jsonb planning
    jsonb grounding
    jsonb quotas
  }
  VAULTSECRET {
    string path PK
    string description
  }
  RUN {
    string id PK
    string tenant_id FK
    timestamptz started_at
    jsonb request
  }
  CONTEXTPKG {
    string id PK
    string run_id FK
    jsonb payload
    float grounding_score
  }
  CITATION {
    string id PK
    string contextpkg_id FK
    string uri
    jsonb spans
  }
  DOC {
    string id PK
    string tenant_id FK
    string uri
    string source
    timestamptz created_at
    jsonb meta
  }
  CHUNK {
    string id PK
    string doc_id FK
    text text
    int page_no
    jsonb tags
    jsonb policy_tags
    bytes digest
  }
```

```mermaid
%% 6 Deployment and topology Flowchart depiction
flowchart LR
  subgraph Client
    AG[Agent LangChain]
  end

  subgraph CM[Context Manager FastAPI]
    AD[Framework Adapter]
    PL[Planner]
    RT[Retrievers]
    RR[Reranker plugin]
    CP[Compressor]
    AS[Assembler]
    PR[LLM Provider Adapter]
    OT[OTEL Exporter]
  end

  subgraph Infra[Data and Infra]
    PG[(Postgres)]
    PV[(pgvector)]
    FS[(Blob or File Store)]
    VA[(Vault)]
    OC[(OTEL Collector)]
  end

  AG --> AD --> PL --> RT
  PL --> RR --> CP --> AS --> AD
  AD --> OT
  PL --> OT
  RT --> OT
  CP --> OT
  AS --> OT
  PR --> OT

  RT --> PG
  RT --> PV
  RT --> FS

  PR -.-> VA
  RT -.-> VA
  OT --> OC
```

```mermaid
%% 7 Delivery timing and stages Timeline
timeline
  title Context Build Stages approx timings
  section Retrieval and Prep
    Query received : 0ms
    Retrieval PG or pgvector : 200-800ms
    Optional rerank : 50-150ms
  section Compression and Assembly
    Extractive compress : 120-400ms
    Assemble and citations : 50-150ms
  section Delivery
    Send ContextPackage : 10-50ms
    OTEL export : async
```

```mermaid
%% 8 Rollout plan Gantt adjust dates as needed
gantt
    title MVP to Phase 2 plan
    dateFormat  YYYY-MM-DD
    section MVP
    Postgres retrieval and file ingestion   :a1, 2025-11-03, 10d
    Planner Compressor Assembler            :a2, after a1, 8d
    OpenRouter provider and LangChain adapter :a3, after a2, 6d
    OTEL and cost accounting                :a4, after a3, 5d
    section Phase 2
    pgvector similarity                     :b1, after a4, 7d
    Reranker plugin optional                :b2, after b1, 6d
    Grounding eval harness                  :b3, after b2, 7d
    LangGraph adapter                       :b4, after b3, 6d
```

```mermaid
%% 9 C4 Model System Context Level 1
flowchart TB
  U[User or Developer]
  AF[Agent Framework LangChain or LangGraph]
  subgraph System[AI Context Manager]
    API[FastAPI HTTP API]
  end
  DB[(Postgres with pgvector)]
  FS[(File Store)]
  VP[(Vault)]
  OR[(OpenRouter or other LLM Providers)]

  U --> AF
  AF --> API
  API --> DB
  API --> FS
  API -.-> VP
  API --> OR
```

```mermaid
%% 10 C4 Model Container Level 2
flowchart TB
  subgraph CM[AI Context Manager]
    API[Container FastAPI Service]
    AD[Container Framework Adapter]
    PL[Container Planner]
    RT[Container Retrievers]
    RR[Container Reranker plugin]
    CP[Container Compressor]
    AS[Container Assembler]
    PR[Container LLM Provider Adapter]
    OB[Container Observability OTEL]
  end

  subgraph Ext[External Systems]
    AF[Agent Framework]
    DB[(Postgres with pgvector)]
    FS[(File Store)]
    VA[(Vault)]
    OR[(OpenRouter or LLMs)]
    OM[(OTEL Collector or Backend)]
  end

  AF --> AD
  AD --> API
  API --> PL
  PL --> RT --> DB
  RT --> FS
  PL --> RR
  PL --> CP --> AS
  PL --> PR --> OR
  API --> OB --> OM
  RT -.-> VA
  PR -.-> VA
```

```mermaid
%% 11 C4 Model Component Level 3
flowchart TB
  subgraph FastAPI_Service
    RouterIngest[Router v1 ingest file]
    RouterContext[Router v1 context build]
    RouterTenant[Router v1 tenants]
    RouterTrace[Router v1 runs id trace]
  end

  subgraph Core
    Adapter[Framework Adapter SPI]
    Planner[Planner]
    Retriever[Retriever SPI and PG pgvector impl]
    Reranker[Reranker SPI NoOp default]
    Compressor[Compressor extractive]
    Assembler[Assembler to ContextPackage]
    Provider[LLM Provider Adapter]
    Guardrails[Policy and Guardrails]
    OTEL[OTEL Tracing and Metrics]
  end

  RouterIngest --> Retriever
  RouterContext --> Planner
  RouterTenant --> Guardrails
  RouterTrace --> OTEL

  Planner --> Guardrails
  Planner --> Retriever
  Planner --> Reranker
  Planner --> Compressor
  Planner --> Assembler
  Planner --> Provider
  Core --> OTEL
```

