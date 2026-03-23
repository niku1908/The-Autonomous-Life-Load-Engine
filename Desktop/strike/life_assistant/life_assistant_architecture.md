# Life Assistant – Architecture & System Flow

## Overview
Life Assistant is an agentic AI assistant designed to reduce cognitive load by helping users manage:

- Tasks
- Groceries
- Meals
- Recipes
- Daily planning

It combines **LLM reasoning, tool usage, vector search, and graph databases** to provide intelligent responses.

---

# High Level Architecture

```mermaid
flowchart TD

User[User Query]

Agent[LifeAssistantAgent]

Planner[Planning Phase]
Executor[Execution Phase]
Reflector[Reflection Phase]

LLM[Grok LLM]

TaskTool[Task Tools]
GroceryTool[Grocery Tools]
MealTool[Meal Tools]
PlannerTool[Planner Tools]

HybridRAG[Hybrid Retrieval]

VectorDB[Pinecone Vector DB]
GraphDB[Neo4j Graph DB]
JSONMemory[JSON Memory]

User --> Agent
Agent --> Planner
Planner --> LLM

Planner --> Executor

Executor --> TaskTool
Executor --> GroceryTool
Executor --> MealTool
Executor --> PlannerTool
Executor --> HybridRAG

HybridRAG --> VectorDB
HybridRAG --> GraphDB
HybridRAG --> JSONMemory

Executor --> Reflector
Reflector --> LLM

Reflector --> Agent
Agent --> User
```

---

# Core Components

## 1. Agent (agent.py)

The **LifeAssistantAgent** orchestrates the whole pipeline.

Main responsibilities:

1. Maintain conversation history
2. Plan which tool to use
3. Execute tools
4. Reflect and generate response

Agent architecture follows:

```
Plan → Execute → Reflect
```

---

# Planning Phase

The agent sends the query to the LLM to determine:

- Intent
- Tools required
- Constraints

Example output from planner:

```
{
  "intent": "FIND_RECIPE",
  "tools": ["hybrid_retrieval.find_recipe"],
  "constraints": {
      "query": "milk pasta garlic 15 minutes"
  }
}
```

---

# Supported Intents

| Intent | Purpose |
|------|------|
ADD_TASK | Add new task |
COMPLETE_TASK | Mark task complete |
UPDATE_GROCERY | Modify grocery inventory |
LOG_MEAL | Log cooked meal |
FIND_RECIPE | Recipe retrieval |
PLAN_DAY | Generate meal plan |
CHECK_GROCERIES | Show grocery inventory |
GENERAL_CHAT | Non‑tool conversation |

---

# Execution Phase

Once intent is known, the agent executes tools.

Example:

```
Intent: FIND_RECIPE
Tool: hybrid_retrieval.find_recipe
```

Execution pipeline:

```
Agent
 ↓
Tool Selection
 ↓
Tool Execution
 ↓
Return Structured Data
```

---

# Tools Layer

## Task Tools

File:

```
tools/task_tools.py
```

Functions:

- add_task()
- complete_task()
- list_tasks()

Data stored in:

```
data/tasks.json
```

---

## Grocery Tools

File:

```
tools/grocery_tools.py
```

Capabilities:

- Update grocery quantities
- Check inventory

Stored in:

```
data/groceries.json
```

---

## Meal Tools

File:

```
tools/meal_tools.py
```

Purpose:

- Log meals cooked
- Retrieve meal history

Stored in:

```
data/meals.json
```

---

## Planner Tools

File:

```
tools/planner_tools.py
```

Used for:

- Generating daily meal plans
- Estimating mental load

Planner logic uses:

```
Tasks
Groceries
Recipe database
Meal history
```

---

# Hybrid Retrieval System

File:

```
rag/hybrid_retrieval.py
```

Combines:

1. **Vector Search**
2. **Graph Filtering**
3. **Inventory Matching**

Pipeline:

```
User Query
     ↓
Pinecone Semantic Search
     ↓
Neo4j Ingredient Matching
     ↓
Inventory Comparison
     ↓
Recipe Scoring
     ↓
Top Recipes Returned
```

---

# Vector Database (Pinecone)

Stores recipe embeddings.

Embedding model:

```
SentenceTransformers
all-mpnet-base-v2
```

Used for:

- semantic recipe search

Example query:

```
quick vegetarian dinner
```

---

# Graph Database (Neo4j)

Used for ingredient relationships.

Graph schema:

```
(Recipe) -[:USES]-> (Ingredient)
(Recipe) -[:HAS_MEAL_TYPE]-> (MealType)
(Recipe) -[:SUITABLE_FOR]-> (Diet)
```

Example query:

```
MATCH (r:Recipe)-[:USES]->(i:Ingredient)
```

Purpose:

- ingredient filtering
- fallback recipe search

---

# JSON Memory Layer

Used for persistent user state.

Files:

```
data/groceries.json
\data/tasks.json
\data/meals.json
\data/conversation_history.json
```

Stores:

- groceries
- tasks
- meal history
- chat history

---

# Recipe Ranking Logic

Recipes are ranked using:

```
score = matching_ingredients / total_ingredients
```

Additional filters:

- cooking time
- diet
- meal type

---

# Meal Planning System

File:

```
tools/planner_tools.py
```

Planner considers:

1. Upcoming tasks
2. Grocery inventory
3. Meal history
4. Recipe complexity

Outputs:

```
Breakfast
Lunch
Dinner
Mental Load Score
Suggestion
```

---

# Mental Load Calculation

Formula:

```
Load = (Tasks × 0.4)
     + (Missing Groceries × 0.3)
     + (Recipe Complexity × 0.3)
```

Range:

```
0 → Easy day
10 → Very busy day
```

---

# Response Generation

Reflection stage converts tool outputs into a final user response.

Example:

```
Meal Plan for Tomorrow

Breakfast: Smoothie
Lunch: Vegetable Khichdi
Dinner: Garlic Pasta

Mental Load Score: 4.1/10
Suggestion: balanced meals are fine today
```

---

# Full Query Flow Example

User query:

```
I have milk and pasta and 15 minutes. What should I cook?
```

Flow:

```
User
 ↓
Agent
 ↓
Intent Detection
 ↓
Hybrid Retrieval Tool
 ↓
Pinecone Search
 ↓
Neo4j Ingredient Filter
 ↓
Recipe Ranking
 ↓
Top Recipes
 ↓
LLM Reflection
 ↓
User Response
```

---

# Project Folder Structure

```
life_assistant/

agent.py
main.py
llm_client.py
config.py

rag/
   hybrid_retrieval.py

vector/
   pinecone_client.py
   recipe_ingest.py
   embeddings_model.py

memory/
   json_memory.py

tools/
   task_tools.py
   grocery_tools.py
   meal_tools.py
   planner_tools.py

graph/
   neo4j_client.py

\data/
   groceries.json
   meals.json
   tasks.json
```

---

# Key Capabilities

The assistant supports:

- Task management
- Grocery tracking
- Recipe recommendation
- Meal planning
- Ingredient reasoning
- Memory of meals
- Semantic recipe search

---

# Technologies Used

| Component | Technology |
|--------|--------|
LLM | Grok API |
Vector DB | Pinecone |
Graph DB | Neo4j |
Embeddings | SentenceTransformers |
Language | Python |
Agent Framework | Custom Plan-Execute-Reflect |

---

# Summary

Life Assistant is a **multi-tool AI agent** combining:

- LLM reasoning
- hybrid RAG retrieval
- graph databases
- structured memory

This architecture enables the assistant to:

- understand user intent
- retrieve relevant knowledge
- reason over constraints
- execute tools
- produce structured helpful responses.

