# News Threading — Knowledge Graph Builder

A pipeline that reads a stream of news articles about a company or person and automatically groups them into **narrative threads** — connected story arcs stored as a knowledge graph in Neo4j. Each time a new article arrives, the system decides whether it continues an existing story or starts a new one, then updates the graph accordingly.

---

## What it does

News about any single entity rarely comes in tidy packages. The same regulatory fine gets reported by twelve outlets, then appealed, then settled — spread across weeks or months. This system resolves that chaos into structured threads:

1. **Ingestion** — Article titles and key-points are embedded with Cohere and stored in Qdrant for fast semantic search.
2. **Thread matching** — For each new article, the system retrieves the most semantically similar active threads from Qdrant, then asks an LLM (Azure OpenAI GPT-5-mini) whether the article belongs to one of those threads or should start a fresh one.
3. **Graph writing** — The decision is persisted in Neo4j. Each article becomes a `News` node; each story arc becomes a `Thread` node; relationships encode how articles connect over time.
4. **Thread summary updates** — When an article joins an existing thread, the thread's rolling summary is rewritten by the LLM to reflect the latest development while discarding stale detail.
5. **Archival** — Threads that have received no updates for a configurable number of days are automatically archived so they don't pollute future matching.

---

## Architecture

```
PostgreSQL (source)
       │
       │  raw articles  (alert_runs_main table)
       ▼
ingest_to_qdrant.py
       │
       │  title + key-point embeddings (Cohere embed-english-v3.0)
       ▼
Qdrant (vector store)
       │
       │  top-K similar active threads
       ▼
thread_maintenance.py  ──── Azure OpenAI (GPT-5-mini) ────►  match / create / update
       │
       │  MERGE / CREATE Cypher
       ▼
Neo4j (knowledge graph)
       │
       │  nodes + relationships
       ▼
view_threads.py  /  index.html  (read & visualise)
```

---

## Neo4j Graph Model

### Node types

| Label | Key properties |
|-------|---------------|
| `News` | `id`, `title`, `alert_id`, `entity_id`, `timestamp`, `key_points`, `sources` |
| `Thread` | `thread_id`, `title`, `summary`, `status` (`Active` / `Archived`), `alert_id`, `entity_id`, `last_updated` |

### Relationship types

| Relationship | Direction | Meaning |
|---|---|---|
| `BELONGS_TO` | `(News)→(Thread)` | This article is part of this story thread |
| `SUCCEEDS` | `(newer:News)→(older:News)` | The newer article follows the older one within the same thread (written when they fall on different calendar dates) |
| `RELATED_THREAD` | `(newer:News)→(older:News)` | Direct LLM-confirmed story-arc link (used in the v1 `build_threads.py` pipeline) |

### Example Cypher — fetch all threads for an entity

```cypher
MATCH (n:News)-[:BELONGS_TO]->(t:Thread)
WHERE t.alert_id = '<alert_id>'
  AND t.entity_id = '<entity_id>'
  AND t.status = 'Active'
RETURN t.title AS thread, collect(n.title) AS articles
ORDER BY t.last_updated DESC
```

### Example Cypher — read an article's full story chain

```cypher
MATCH path = (latest:News {id: '<news_id>'})-[:SUCCEEDS*0..]->(oldest:News)
RETURN [n IN nodes(path) | {title: n.title, ts: n.timestamp}] AS timeline
```

---

## Tech Stack

| Component | Technology |
|---|---|
| Vector store | [Qdrant](https://qdrant.tech) (cloud) |
| Embeddings | [Cohere](https://cohere.com) `embed-english-v3.0` (1024-dim) |
| LLM | Azure OpenAI GPT-5-mini |
| Knowledge graph | [Neo4j Aura](https://neo4j.com/cloud/aura/) |
| Source database | PostgreSQL (Azure) |
| Language | Python 3.11+ (async via `asyncio` / `asyncpg`) |

---

## Data Source

The news articles processed by this pipeline were collected from a separate intelligence-gathering project. That project is not part of this repository. The expected schema for each article row is:

```
alert_runs_main (
    alert_id       UUID,
    entity_id      UUID,
    run_timestamp  TIMESTAMPTZ,
    combined_result JSONB   -- list of {title, keyPoints, sources}
)
```

Any PostgreSQL source with this shape will work.

---

## Setup

```bash
# 1. Clone / navigate to this directory
cd news_threading_poc

# 2. Run the setup script (creates venv, installs deps)
bash setup.sh

# 3. Fill in credentials
cp .env.example .env
# edit .env
```

Required credentials (see `.env.example`):

- **Qdrant** — cluster URL + API key
- **Cohere** — API key
- **Neo4j Aura** — connection URI + username + password
- **Azure OpenAI** — endpoint + API key + API version
- **PostgreSQL** — host, port, database, user, password

---

## Running the Pipeline

Activate the virtual environment first:

```bash
source venv/bin/activate
```

### Step 1 — Verify Neo4j connectivity

```bash
python test_neo4j.py
```

### Step 2 — Ingest news titles into Qdrant

```bash
python ingest_to_qdrant.py <alert_id> <entity_id>
```

This reads all historical runs from PostgreSQL, generates Cohere embeddings for each article title, and upserts them into the Qdrant collection `news_threads_v2`.

### Step 3 — Build the knowledge graph

```bash
python thread_maintenance.py <alert_id> <entity_id>
```

Processes articles chronologically. For each article the pipeline:
- Embeds the article text and searches Qdrant for the top-K active threads
- Asks GPT-5-mini to pick the best matching thread or declare it a new one
- Creates / updates the `Thread` node in Neo4j and links the `News` node via `BELONGS_TO`
- Maintains a `SUCCEEDS` chain within each thread
- Archives threads idle for more than `THREAD_INACTIVITY_DAYS` (default 30)

### Step 4 — View threads

```bash
python view_threads.py <alert_id> <entity_id>
```

Prints all thread chains with their depth and timeline to the terminal.

Open `index.html` in a browser for an interactive visual representation.

---

## Utility Scripts

| Script | Purpose |
|---|---|
| `query_qdrant.py` | Semantic search over ingested article titles |
| `create_indexes.py` | One-time setup: create Qdrant payload indexes for `alert_id` / `entity_id` |
| `build_threads.py` | Alternative v1 pipeline — direct article-to-article `RELATED_THREAD` linking without `Thread` nodes |

---

## Configuration

All tuneable parameters live in `poc_config.py`:

| Parameter | Default | Description |
|---|---|---|
| `TOP_K_SIMILAR` | `5` | Qdrant candidates retrieved per article (v1 pipeline) |
| `TOP_K_THREADS` | `5` | Qdrant thread candidates retrieved per article (v2 pipeline) |
| `TIME_DELTA_DAYS` | `7` | Max days apart to consider two articles the same event (v1) |
| `THREAD_INACTIVITY_DAYS` | `30` | Days of silence before a thread is archived |
| `COHERE_MODEL` | `embed-english-v3.0` | Embedding model |
| `GPT5_MINI_MODEL` | `gpt-5-mini` | Azure OpenAI deployment name |
