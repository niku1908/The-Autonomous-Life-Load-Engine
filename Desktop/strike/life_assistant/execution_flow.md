# AI Life Assistant - Execution Flow

## Architecture

User Query -> LLM Planner -> Tool Execution -> Context Aggregation -> LLM Response

---

## Components

### JSON Memory
Stores:

- tasks.json
- groceries.json
- meals.json
- profile.json

### Pinecone Vector DB
Stores recipe embeddings for semantic search.

### Neo4j Graph DB
Stores relationships:

- Recipe -> Ingredient
- User -> Task
- User -> Cooked Meal

---

## Query Flow

1. User sends query
2. Agent sends query + tools to LLM
3. LLM decides which tools to use
4. Tools fetch data
5. Context is assembled
6. LLM generates final answer

---

## Hybrid Retrieval

Vector Search -> Pinecone
Ingredient Filtering -> Neo4j
Final Reasoning -> LLM

---

## Example Query

"Give me dish with milk and pasta under 20 minutes"

Flow:

1. Read groceries.json
2. Vector search recipes
3. Filter recipes using ingredient graph
4. Apply time constraint
5. Generate recommendation

---

## Agent Loop

receive_query()
-> detect_intent()
-> choose_tools()
-> execute_tools()
-> aggregate_context()
-> generate_response()

---

## Goal

Reduce cognitive load by managing:

- meals
- groceries
- work tasks
