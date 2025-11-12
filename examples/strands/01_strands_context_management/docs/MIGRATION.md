# Migration Guide: Adopting the Hybrid Architecture

This guide provides step-by-step instructions for migrating from various existing implementations to the hybrid AWS Strands + Custom Context Management architecture.

## Migration Scenarios

### 1. From Custom Context Manager to Hybrid
### 2. From Pure AWS Strands to Hybrid
### 3. From LangGraph to Hybrid
### 4. From Scratch Implementation

---

## Scenario 1: Custom Context Manager → Hybrid

If you have an existing custom context manager implementation (like the one in `../06_context_manager_two_step`), this migration preserves your investment while adding Strands capabilities.

### Pre-Migration Assessment

**What You Keep:**
- ✅ Tuning profiles system
- ✅ Two-stage retrieval pipeline
- ✅ Quality scoring capabilities
- ✅ Multi-tenant data isolation
- ✅ Document processing pipeline

**What You Gain:**
- 🆕 Multi-agent orchestration
- 🆕 Model-first planning
- 🆕 Production session management
- 🆕 AWS ecosystem integration
- 🆕 Reduced maintenance overhead

### Phase 1: Tool Extraction (Week 1)

#### 1.1 Analyze Current Implementation
```bash
# Review your current structure
ls -la examples/langgraph/06_context_manager_two_step/shared/

# Key components to migrate:
# - shared/context_manager/core.py → strands_tools/
# - shared/context_manager/retrieval.py → strands_tools/retrieval_tool.py
# - shared/context_manager/quality.py → strands_tools/quality_tool.py
# - shared/tuning_profiles.py → shared/tuning_profiles.py
```

#### 1.2 Extract Core Logic
```python
# Before: Custom context manager node
def weather_node(state: ContextualAgentState):
    context_package = context_manager.build_context(
        query=state["messages"][-1].content,
        tenant_id=state["tenant_id"],
        session_id=state["session_id"]
    )
    # Business logic here
    return {"messages": state["messages"] + [response]}

# After: Business logic extracted
def extract_weather_logic(context_package):
    """Pure business logic without framework dependencies"""
    # Core weather processing logic
    return processed_data
```

#### 1.3 Create Strands Tool Wrappers
```python
# New: Strands tool wrapper
@tool
def weather_analysis_tool(
    query: str,
    location: str,
    tenant_id: str = "default"
) -> str:
    """Weather analysis using custom context management"""

    # Use existing retrieval engine
    retrieval_result = advanced_retrieval(
        query=f"weather in {location}: {query}",
        profile_name="conversational",
        tenant_id=tenant_id
    )

    # Apply extracted business logic
    analysis = extract_weather_logic(retrieval_result)

    return json.dumps(analysis)
```

### Phase 2: Agent Migration (Week 2)

#### 2.1 Convert Nodes to Agents
```python
# Before: LangGraph workflow
def create_weather_workflow():
    workflow = StateGraph(ContextualAgentState)
    workflow.add_node("weather", weather_node)
    workflow.add_node("validation", validation_node)
    return workflow.compile()

# After: Strands agent with tools
def create_weather_agent(tenant_id: str):
    return Agent(
        name="weather_assistant",
        tools=[
            weather_analysis_tool,
            validate_response_quality,
            advanced_retrieval
        ],
        instructions="""You are a weather analysis assistant.
        Use the weather_analysis_tool to get accurate weather information.
        Always validate response quality before providing answers.""",
        # Apply profile settings
        **get_profile("conversational").get_strands_model_config()
    )
```

#### 2.2 Session Management Migration
```python
# Before: Custom session handling
session_state = {
    "tenant_id": tenant_id,
    "session_id": session_id,
    "messages": messages,
    "context_metadata": metadata
}

# After: Strands session with tenant isolation
session_id = create_tenant_session(
    tenant_id=tenant_id,
    user_id=user_id,
    session_metadata=json.dumps(metadata)
)

agent = create_weather_agent(tenant_id)
response = agent(message, session_id=session_id)
```

### Phase 3: Profile Integration (Week 3)

#### 3.1 Migrate Tuning Profiles
Your existing profiles can be directly imported:

```python
# Your existing profiles work as-is
from shared.tuning_profiles import (
    KNOWLEDGE_HEAVY_PROFILE,
    PRECISION_CRITICAL_PROFILE,
    CONVERSATIONAL_PROFILE,
    CREATIVE_PROFILE
)

# Configure agent with profile
configure_profile("knowledge_heavy")
research_agent = create_knowledge_heavy_agent("research_assistant", tenant_id)
```

#### 3.2 Profile-Specific Agents
```python
# Create specialized agents for different use cases
agents = {
    "research": create_knowledge_heavy_agent("research", tenant_id),
    "support": create_conversational_agent("support", tenant_id),
    "analysis": create_precision_critical_agent("analysis", tenant_id),
    "creative": create_creative_agent("creative", tenant_id)
}

# Route queries to appropriate agent
def route_query(query: str):
    if "research" in query.lower():
        return agents["research"]
    elif "analyze" in query.lower():
        return agents["analysis"]
    # ... more routing logic
```

### Phase 4: Multi-Agent Enhancement (Week 4)

#### 4.1 Create Multi-Agent Workflows
```python
# Enhance with multi-agent patterns
from hybrid_agents import create_multi_agent_workflow, MultiAgentConfig

config = MultiAgentConfig(
    workflow_name="weather_analysis",
    tenant_id=tenant_id,
    enable_specialized_agents=True,
    require_quality_validation=True
)

workflow = create_multi_agent_workflow(config)

# Use coordinator for complex queries
response = workflow["agents"]["coordinator"](
    "Provide a comprehensive weather analysis for agricultural planning"
)
```

### Phase 5: Production Deployment (Week 5)

#### 5.1 AWS Integration
```python
# Deploy to AWS infrastructure
from strands.deployment import deploy_to_agentcore

deployment_config = {
    "runtime": "agentcore",
    "memory": "2048MB",
    "timeout": "5m",
    "environment": {
        "VECTOR_STORE_TYPE": "opensearch",
        "SESSION_MANAGER": "s3",
        "S3_BUCKET": "weather-agent-sessions"
    }
}

deploy_to_agentcore(weather_agent, deployment_config)
```

#### 5.2 Monitoring Integration
```python
# Enhanced observability
import boto3

cloudwatch = boto3.client('cloudwatch')

def log_quality_metrics(quality_metrics):
    cloudwatch.put_metric_data(
        Namespace='WeatherAgent/Quality',
        MetricData=[
            {
                'MetricName': 'ConfidenceScore',
                'Value': quality_metrics['confidence_score'],
                'Unit': 'None'
            },
            {
                'MetricName': 'GroundingScore',
                'Value': quality_metrics['grounding_score'],
                'Unit': 'None'
            }
        ]
    )
```

---

## Scenario 2: Pure AWS Strands → Hybrid

If you have an existing Strands implementation and want to add advanced context management.

### Assessment

**What You Keep:**
- ✅ Strands agent orchestration
- ✅ Session management
- ✅ Multi-agent patterns
- ✅ AWS deployment integration

**What You Gain:**
- 🆕 Advanced two-stage retrieval
- 🆕 Quality scoring and validation
- 🆕 Tuning profiles for optimization
- 🆕 Multi-tenant data isolation

### Phase 1: Add Retrieval Tools (Week 1)

```python
# Before: Basic Strands agent
agent = Agent(
    name="assistant",
    instructions="You are a helpful assistant"
)

# After: Enhanced with custom retrieval
from strands_tools import advanced_retrieval, validate_response_quality

enhanced_agent = Agent(
    name="assistant",
    tools=[advanced_retrieval, validate_response_quality],
    instructions="""You are a helpful assistant with advanced retrieval capabilities.

    Always use advanced_retrieval to find relevant information.
    Validate response quality before providing answers."""
)
```

### Phase 2: Profile Integration (Week 2)

```python
# Add profile-based behavior
from strands_tools import configure_profile

# Create profile-specific agents
def create_enhanced_agent(profile_name: str):
    # Configure profile
    profile_result = configure_profile(profile_name)
    profile_data = json.loads(profile_result)

    # Create agent with profile settings
    return Agent(
        name=f"{profile_name}_agent",
        tools=[advanced_retrieval, validate_response_quality],
        instructions=profile_data["system_prompt_template"],
        **profile_data["model_config"]
    )
```

### Phase 3: Quality Enhancement (Week 3)

```python
# Add quality validation workflow
async def enhanced_response_workflow(agent, query, tenant_id):
    # Get response with retrieval
    response = agent(f"Use advanced_retrieval for: {query}")

    # Validate quality
    validation = validate_response_quality(
        response=response,
        query=query,
        profile_name="conversational",
        tenant_id=tenant_id
    )

    validation_data = json.loads(validation)

    # Return enhanced response with quality metrics
    return {
        "response": response,
        "quality": validation_data["quality_scores"],
        "confidence": validation_data["quality_scores"]["confidence_score"]
    }
```

---

## Scenario 3: LangGraph → Hybrid

Migrating from LangGraph to the hybrid architecture.

### Key Changes

**From LangGraph Patterns:**
```python
# Before: LangGraph state management
class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    documents: list

def retrieval_node(state):
    # Manual retrieval implementation
    pass

def generation_node(state):
    # Manual generation
    pass

workflow = StateGraph(State)
workflow.add_node("retrieve", retrieval_node)
workflow.add_node("generate", generation_node)
```

**To Strands + Tools:**
```python
# After: Strands with custom tools
agent = Agent(
    name="assistant",
    tools=[advanced_retrieval, validate_response_quality],
    instructions="Use tools for retrieval and validation"
)

# Strands handles the workflow orchestration
response = agent("Find information about X")
```

### Migration Steps

1. **Extract Business Logic**: Separate domain logic from LangGraph orchestration
2. **Convert to Tools**: Transform LangGraph nodes into Strands tools
3. **Simplify State**: Let Strands handle state management
4. **Enhance Quality**: Add quality validation and scoring

---

## Scenario 4: From Scratch Implementation

Starting fresh with the hybrid architecture.

### Quick Start Guide

#### 1. Setup Environment
```bash
# Clone or create project structure
mkdir my-hybrid-agent
cd my-hybrid-agent

# Copy structure from reference implementation
cp -r examples/strands/01_strands_context_management/* .

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your settings
```

#### 2. Initialize Systems
```python
import asyncio
from strands_tools import initialize_retrieval_tool, RetrievalToolConfig

async def setup():
    # Initialize retrieval
    config = RetrievalToolConfig(
        vector_store_path="./vector_db",
        embedding_model="all-MiniLM-L6-v2"
    )
    await initialize_retrieval_tool(config)

asyncio.run(setup())
```

#### 3. Create Your First Agent
```python
from hybrid_agents import create_conversational_agent

# Create agent
agent = create_conversational_agent(
    agent_name="my_assistant",
    tenant_id="my_company"
)

# Add documents
from strands_tools import add_documents_to_knowledge_base
import json

docs = [{"content": "Your document content here"}]
add_documents_to_knowledge_base(
    documents=json.dumps(docs),
    tenant_id="my_company"
)

# Use agent (when Strands is available)
# response = agent("What do you know about X?")
```

#### 4. Customize for Your Domain

**Add Domain-Specific Profiles:**
```python
from shared import create_custom_profile

medical_profile = create_custom_profile(
    name="medical_assistant",
    description="Medical information with high accuracy requirements",
    base_profile="precision_critical",
    overrides={
        "grounding_minimum": 0.95,
        "require_citations": True,
        "temperature": 0.1
    }
)
```

**Create Domain Tools:**
```python
@tool
def medical_diagnosis_tool(symptoms: str, patient_history: str) -> str:
    """Medical diagnosis tool with quality validation"""
    # Your domain-specific logic here
    diagnosis = analyze_symptoms(symptoms, patient_history)

    # Validate with high standards
    validation = validate_response_quality(
        response=diagnosis,
        query=symptoms,
        profile_name="medical_assistant",
        min_confidence=0.95
    )

    return json.dumps({
        "diagnosis": diagnosis,
        "confidence": validation["confidence_score"]
    })
```

---

## Migration Validation Checklist

### Functionality Verification
- [ ] All custom retrieval capabilities preserved
- [ ] Quality scoring working correctly
- [ ] Multi-tenant isolation functioning
- [ ] Profile-based behavior confirmed
- [ ] Session management operational

### Performance Validation
- [ ] Retrieval latency within acceptable bounds
- [ ] Quality scoring not creating bottlenecks
- [ ] Memory usage reasonable
- [ ] Concurrent user support verified

### Quality Assurance
- [ ] Response quality metrics >= baseline
- [ ] Confidence scores calibrated correctly
- [ ] Error handling robust
- [ ] Fallback mechanisms working

### Production Readiness
- [ ] AWS deployment tested
- [ ] Monitoring and alerting configured
- [ ] Security measures implemented
- [ ] Documentation updated
- [ ] Team training completed

---

## Common Migration Challenges

### 1. State Management Differences
**Issue**: LangGraph explicit state vs Strands implicit state
**Solution**: Use session storage for persistent state, tools for stateless operations

### 2. Tool Interface Limitations
**Issue**: Complex data structures don't serialize well to JSON
**Solution**: Use structured tools, split complex operations, leverage session storage

### 3. Profile Configuration Complexity
**Issue**: Too many parameters to configure
**Solution**: Start with built-in profiles, customize incrementally, use profile comparison tools

### 4. Multi-Agent Coordination
**Issue**: Complex workflows difficult to express
**Solution**: Use Strands agent-to-agent patterns, implement coordinator agents, leverage workflow utilities

### 5. Quality Metric Calibration
**Issue**: Quality scores don't match domain expectations
**Solution**: Domain-specific profile tuning, custom quality functions, iterative calibration

---

## Post-Migration Optimization

### 1. Profile Tuning
- Monitor usage patterns
- Adjust quality thresholds based on real data
- Create domain-specific profiles
- A/B test different configurations

### 2. Performance Optimization
- Cache frequently retrieved documents
- Optimize embedding model selection
- Tune vector store configuration
- Implement result streaming

### 3. Quality Improvement
- Collect user feedback on responses
- Implement active learning for quality scoring
- Refine grounding calculation methods
- Add domain-specific quality checks

### 4. Operational Excellence
- Set up comprehensive monitoring
- Implement automated testing
- Create runbooks for common issues
- Establish SLAs and alerting

This migration guide provides a structured approach to adopting the hybrid architecture while preserving your existing investments and capabilities.