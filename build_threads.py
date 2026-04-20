"""
Script 3: Build News Threads with LLM Classification
Processes news chronologically, compares with similar older news, and builds thread relationships in Neo4j
"""
import asyncio
import asyncpg
import cohere
import json
import httpx
from openai import AsyncAzureOpenAI
from neo4j import AsyncGraphDatabase
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import uuid
import sys
import os

# Import POC config
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)
import poc_config

# Add parent directory to access project helpers
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Azure OpenAI credentials
AZURE_OPENAI_4_1_MODELS_KEY = os.getenv("AZURE_OPENAI_4_1_MODELS_KEY", "")
AZURE_OPENAI_4_1_MODELS_ENDPOINT = os.getenv("AZURE_OPENAI_4_1_MODELS_ENDPOINT", "")
AZURE_OPENAI_4_1_MODELS_VERSION = os.getenv("AZURE_OPENAI_4_1_MODELS_VERSION", "2025-01-01-preview")

# Don't create client at module level - will create in functions to avoid proxy issues

# Shared httpx client for Azure OpenAI.
# This avoids OpenAI SDK constructing a default httpx client that may pass
# incompatible kwargs (e.g. `proxies=` vs `proxy=` depending on httpx version).
_AZURE_HTTPX_CLIENT: Optional[httpx.AsyncClient] = None


def _get_azure_httpx_client() -> httpx.AsyncClient:
    global _AZURE_HTTPX_CLIENT
    if _AZURE_HTTPX_CLIENT is None:
        _AZURE_HTTPX_CLIENT = httpx.AsyncClient(follow_redirects=True)
    return _AZURE_HTTPX_CLIENT


# Database credentials
DB_HOST = "YOUR_POSTGRES_HOST"
DB_USER = "YOUR_POSTGRES_USER"
DB_PORT = 5432
DB_NAME = "alerts_production"
DB_PASSWORD = "YOUR_POSTGRES_PASSWORD"

# Initialize clients
cohere_client = cohere.Client(api_key=poc_config.COHERE_API_KEY)
qdrant_client = QdrantClient(url=poc_config.QDRANT_URL, api_key=poc_config.QDRANT_API_KEY)
neo4j_driver = AsyncGraphDatabase.driver(
    poc_config.NEO4J_URI,
    auth=(poc_config.NEO4J_USERNAME, poc_config.NEO4J_PASSWORD)
)

def ensure_qdrant_indexes():
    """Ensure payload indexes exist for alert_id and entity_id in Qdrant"""
    try:
        # Check if collection exists
        collections = qdrant_client.get_collections().collections
        collection_names = [col.name for col in collections]
        
        if poc_config.COLLECTION_NAME not in collection_names:
            print(f"⚠️  WARNING: Collection {poc_config.COLLECTION_NAME} does not exist!")
            print(f"   Please run ingest_to_qdrant.py first.")
            return False
        
        # Try to create indexes (will silently succeed if they already exist)
        try:
            qdrant_client.create_payload_index(
                collection_name=poc_config.COLLECTION_NAME,
                field_name="alert_id",
                field_schema="keyword"
            )
        except Exception:
            pass  # Index already exists or other non-critical error
        
        try:
            qdrant_client.create_payload_index(
                collection_name=poc_config.COLLECTION_NAME,
                field_name="entity_id",
                field_schema="keyword"
            )
        except Exception:
            pass  # Index already exists or other non-critical error
        
        return True
    except Exception as e:
        print(f"⚠️  Warning: Could not verify/create Qdrant indexes: {e}")
        return False


async def test_neo4j_connection() -> bool:
    """Test Neo4j connection before starting the pipeline"""
    try:
        async with neo4j_driver.session(database=poc_config.NEO4J_DATABASE) as session:
            result = await session.run("RETURN 1 as test")
            await result.single()
        return True
    except Exception as e:
        print(f"❌ Neo4j connection failed: {e}")
        print(f"\n💡 Troubleshooting:")
        print(f"   1. Check if Neo4j Aura instance is running (may be paused)")
        print(f"   2. Verify credentials in poc_config.py")
        print(f"   3. Check network connectivity")
        print(f"   4. Ensure your IP is allowlisted in Neo4j Aura\n")
        return False


# LLM Prompts
STORY_ARC_PROMPT = """You are a news analyst tracking corporate narratives.
Context: Both titles refer to the same company.

Task: Determine if Title NEW belongs to the same "story arc" or "topic thread" as Title OLD.

Title OLD: "{title_old}"
Title NEW: "{title_new}"

Guidelines for "True" (Same Story Arc):
- Same event reported by different sources or with updated details.
- Developing story: Title NEW is a direct consequence, reaction, or follow-up to Title OLD (e.g., Accusation -> Denial, Fine -> Appeal, Launch -> Review).
- Causal link: If the event in Title OLD clearly caused the event in Title NEW.

Guidelines for "False" (Different Event):
- Completely different topic (e.g., Earnings Report vs. New Product Launch).
- Unrelated legal cases or business deals.
- Distinct timeline (events separated by months with no causal link).

Return in JSON format:
{{"output": "true", "explanation": "brief reason linking the events or noting the disconnect"}}"""

EVENT_DEDUP_PROMPT = """You are a Knowledge Graph Editor performing event de-duplication.
Context: You have two news summaries that definitively belong to the same story arc.

Task: Determine if News NEW describes the *exact same specific event instance* as News OLD (merge them), or if it describes a *subsequent development/reaction* (create a new node).

News OLD:
Title: {title_old}
Key Points: {keypoints_old}

News NEW:
Title: {title_new}
Key Points: {keypoints_new}

### Guidelines for "true" (Same Event Instance)
Return "true" if the CORE ACTION is identical, even if details conflict.
* **Conflicting Numbers:** One report says "6 crore penalty," the other says "7 crore penalty." → TRUE (It is the same penalty event; details will be reconciled later).
* **Source Variations:** "Rumored report" vs. "Official confirmation" of the same move. → TRUE (Unless the confirmation changes the outcome).
* **Re-hashing:** News NEW repeats the old event to provide context, without adding a new meaningful action.

### Guidelines for "false" (New Development/Phase)
Return "false" only if the state of the story has progressed.
* **Action vs. Reaction:** "Company fined" (OLD) vs. "Company appeals fine" (NEW). → FALSE (Distinct events).
* **Progression:** "Proposed Merger" (OLD) vs. "Merger Approved" (NEW). → FALSE.
* **New Consequence:** "Scam unearthed" (OLD) vs. "CEO arrested for scam" (NEW). → FALSE.

### Decision Filter
Ask: "Is News NEW a *sequel* to News OLD, or just a *remake*?"
* Sequel (New action/time forward) = false
* Remake (Same action, different direction/details) = true

Return in JSON format:
{{"output": "true", "explanation": "Briefly state if the core action is identical or if a new step occurred."}}"""


def get_embedding(text: str) -> List[float]:
    """Generate embedding for text using Cohere"""
    response = cohere_client.embed(
        texts=[text],
        model=poc_config.COHERE_MODEL,
        input_type="search_query"
    )
    return response.embeddings[0]


async def fetch_all_news_chronologically(alert_id: str, entity_id: str) -> List[Dict[str, Any]]:
    """
    Fetch ALL news items chronologically (oldest first) with full metadata
    """
    conn = await asyncpg.connect(
        host=DB_HOST, port=DB_PORT, database=DB_NAME,
        user=DB_USER, password=DB_PASSWORD
    )

    try:
        query = """
            SELECT combined_result, run_timestamp
            FROM alert_runs_main
            WHERE alert_id = $1 AND entity_id = $2
            ORDER BY run_timestamp ASC
        """
        rows = await conn.fetch(query, uuid.UUID(alert_id), uuid.UUID(entity_id))

        all_news = []
        for row in rows:
            combined_result = row["combined_result"]
            run_timestamp = row["run_timestamp"]

            # Parse JSONB
            if isinstance(combined_result, str):
                combined_result = json.loads(combined_result)

            if not isinstance(combined_result, list):
                continue

            # Extract each news item with full metadata
            for item in combined_result:
                if isinstance(item, dict) and "title" in item:
                    all_news.append({
                        "title": item["title"],
                        "key_points": item.get("keyPoints", []),
                        "sources": item.get("sources", []),
                        "run_timestamp": run_timestamp,
                        "alert_id": alert_id,
                        "entity_id": entity_id
                    })

        return all_news

    finally:
        await conn.close()


def search_similar_older_news(
    title: str,
    current_timestamp: datetime,
    alert_id: str,
    entity_id: str,
    top_k: int = 5
) -> List[Dict[str, Any]]:
    """
    Search for similar news that are OLDER or SAME timestamp (but not the exact same title)
    """
    query_embedding = get_embedding(title)

    # Filter: only news with matching alert_id and entity_id
    # We'll filter by timestamp manually since Qdrant string comparison is complex
    results = qdrant_client.search(
        collection_name=poc_config.COLLECTION_NAME,
        query_vector=query_embedding,
        query_filter=Filter(
            must=[
                FieldCondition(key="alert_id", match={"value": alert_id}),
                FieldCondition(key="entity_id", match={"value": entity_id})
            ]
        ),
        limit=top_k * 3  # Get more results to filter manually
    )

    # Manually filter to include news with older or same timestamp, but exclude exact same title
    filtered_results = [
        result for result in results
        if (result.payload.get("run_timestamp", "") <= current_timestamp.isoformat()
            and result.payload.get("title", "") != title)  # Exclude same title
    ]

    # De-dupe candidates (Qdrant can return the same story multiple times).
    # Preserve order (higher score first) by keeping the first occurrence.
    seen_keys = set()
    unique_results = []
    for result in filtered_results:
        key = (result.payload.get("title", ""), result.payload.get("run_timestamp", ""))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        unique_results.append(result)

    # Return top_k results
    return unique_results[:top_k]


async def check_story_arc(title_new: str, title_old: str) -> Dict[str, Any]:
    """
    Stage 1: Check if two titles belong to same story arc using GPT-5 mini
    """
    # Create client inside function to avoid proxy issues
    azure_client = AsyncAzureOpenAI(
        azure_endpoint=AZURE_OPENAI_4_1_MODELS_ENDPOINT,
        api_key=AZURE_OPENAI_4_1_MODELS_KEY,
        api_version=AZURE_OPENAI_4_1_MODELS_VERSION,
        http_client=_get_azure_httpx_client(),
    )
    
    prompt = STORY_ARC_PROMPT.format(title_old=title_old, title_new=title_new)

    try:
        response = await azure_client.chat.completions.create(
            model="gpt-5-mini",
            messages=[
                {"role": "system", "content": "You are a news analyst tracking corporate narratives."},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"},
            reasoning_effort="medium"
        )
        
        raw_response = response.choices[0].message.content
        result = json.loads(raw_response)
        return {
            "is_same_arc": result.get("output", "false").lower() == "true",
            "explanation": result.get("explanation", "")
        }
    except Exception as e:
        print(f"Error in story arc check: {e}")
        return {"is_same_arc": False, "explanation": f"Error: {str(e)}"}


async def check_event_dedup(
    title_new: str,
    keypoints_new: List[str],
    title_old: str,
    keypoints_old: List[str],
    timestamp_new: datetime,
    timestamp_old: datetime
) -> Dict[str, Any]:
    """
    Stage 2: Check if two news describe same event instance using GPT-5 mini
    Includes 7-day time delta check
    """
    # Create client inside function to avoid proxy issues
    azure_client = AsyncAzureOpenAI(
        azure_endpoint=AZURE_OPENAI_4_1_MODELS_ENDPOINT,
        api_key=AZURE_OPENAI_4_1_MODELS_KEY,
        api_version=AZURE_OPENAI_4_1_MODELS_VERSION,
        http_client=_get_azure_httpx_client(),
    )
    
    # Time delta check: if >7 days apart, force to False (new development)
    time_delta = abs((timestamp_new - timestamp_old).days)
    if time_delta > poc_config.TIME_DELTA_DAYS:
        return {
            "is_same_event": False,
            "explanation": f"Time delta {time_delta} days > {poc_config.TIME_DELTA_DAYS} days threshold",
            "relationship_type": "sequel"
        }

    prompt = EVENT_DEDUP_PROMPT.format(
        title_old=title_old,
        keypoints_old="\n".join(f"- {kp}" for kp in keypoints_old) if keypoints_old else "N/A",
        title_new=title_new,
        keypoints_new="\n".join(f"- {kp}" for kp in keypoints_new) if keypoints_new else "N/A"
    )

    try:
        response = await azure_client.chat.completions.create(
            model="gpt-5-mini",
            messages=[
                {"role": "system", "content": "You are a Knowledge Graph Editor performing event de-duplication."},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"},
            reasoning_effort="medium"
        )
        
        raw_response = response.choices[0].message.content
        result = json.loads(raw_response)
        is_same = result.get("output", "false").lower() == "true"
        return {
            "is_same_event": is_same,
            "explanation": result.get("explanation", ""),
            "relationship_type": "remake" if is_same else "sequel"
        }
    except Exception as e:
        print(f"Error in event dedup check: {e}")
        return {
            "is_same_event": False,
            "explanation": f"Error: {str(e)}",
            "relationship_type": "sequel"
        }


async def create_news_node(news: Dict[str, Any]) -> str:
    """
    Create a news node in Neo4j, returns node ID
    """
    node_id = str(uuid.uuid4())

    async with neo4j_driver.session(database=poc_config.NEO4J_DATABASE) as session:
        await session.run("""
            CREATE (n:News {
                id: $id,
                title: $title,
                alert_id: $alert_id,
                entity_id: $entity_id,
                timestamp: datetime($timestamp),
                key_points: $key_points,
                sources: $sources,
                created_at: datetime()
            })
        """,
            id=node_id,
            title=news["title"],
            alert_id=news["alert_id"],
            entity_id=news["entity_id"],
            timestamp=news["run_timestamp"].isoformat(),
            key_points=news["key_points"],
            sources=news["sources"]
        )

    return node_id


async def create_thread_relationship(
    new_node_id: str,
    old_node_id: str,
    similarity_score: float,
    relationship_type: str,
    explanation: str
):
    """
    Create RELATED_THREAD relationship from new -> old
    """
    async with neo4j_driver.session(database=poc_config.NEO4J_DATABASE) as session:
        await session.run("""
            MATCH (new:News {id: $new_id})
            MATCH (old:News {id: $old_id})
            MERGE (new)-[r:RELATED_THREAD]->(old)
            ON CREATE SET
                r.created_at = datetime()
            SET
                r.similarity_score = $score,
                r.relationship_type = $rel_type,
                r.explanation = $explanation,
                r.updated_at = datetime()
        """,
            new_id=new_node_id,
            old_id=old_node_id,
            score=similarity_score,
            rel_type=relationship_type,
            explanation=explanation
        )


async def create_succeeds_relationship(
    newer_node_id: str,
    older_node_id: str,
    days_apart: int,
):
    """
    Create SUCCEEDS relationship from newer -> older (across calendar dates).
    """
    async with neo4j_driver.session(database=poc_config.NEO4J_DATABASE) as session:
        await session.run("""
            MATCH (newer:News {id: $newer_id})
            MATCH (older:News {id: $older_id})
            MERGE (newer)-[r:SUCCEEDS]->(older)
            ON CREATE SET
                r.created_at = datetime()
            SET
                r.days_apart = $days_apart,
                r.updated_at = datetime()
        """,
            newer_id=newer_node_id,
            older_id=older_node_id,
            days_apart=days_apart
        )


async def process_threading_pipeline(alert_id: str, entity_id: str):
    """
    Main threading pipeline
    """
    print("=" * 80)
    print("NEWS THREADING PIPELINE")
    print("=" * 80)
    print(f"\nAlert ID:  {alert_id}")
    print(f"Entity ID: {entity_id}\n")

    # Initialize: Ensure Qdrant indexes exist
    print("🔧 Ensuring Qdrant indexes exist...")
    if not ensure_qdrant_indexes():
        print("⚠️  Warning: Could not verify Qdrant indexes, proceeding anyway...")
    else:
        print("✓ Qdrant indexes ready\n")

    # Test Neo4j connection
    print("🔧 Testing Neo4j connection...")
    if not await test_neo4j_connection():
        print("❌ Cannot proceed without Neo4j connection. Exiting.\n")
        return
    print("✓ Neo4j connection successful\n")

    # Step 1: Fetch all news chronologically
    print("📥 Fetching all news chronologically...")
    all_news = await fetch_all_news_chronologically(alert_id, entity_id)
    print(f"✓ Found {len(all_news)} news items\n")

    if not all_news:
        print("❌ No news found")
        return

    # Create a mapping: title -> node_id for Neo4j lookups
    news_nodes = {}

    # Step 2: Process each news item (oldest to newest)
    total_relationships = 0
    total_succeeds = 0

    for idx, news in enumerate(all_news, 1):
        title = news["title"]
        timestamp = news["run_timestamp"]

        print(f"\n{'─' * 80}")
        print(f"[{idx}/{len(all_news)}] Processing: {title[:80]}...")
        print(f"             Timestamp: {timestamp}")

        # Create Neo4j node for this news
        node_id = await create_news_node(news)
        news_nodes[title] = node_id
        print(f"✓ Created Neo4j node: {node_id}")

        # Skip first news (no older news to compare)
        if idx == 1:
            print("  (First news item - no comparison)")
            continue

        # Step 3: Search for similar older news
        print(f"\n🔍 Searching top {poc_config.TOP_K_SIMILAR} similar older news...")
        similar_results = search_similar_older_news(
            title, timestamp, alert_id, entity_id, top_k=poc_config.TOP_K_SIMILAR
        )

        if not similar_results:
            print("  ⚠️  No similar older news found")
            continue

        print(f"  Found {len(similar_results)} candidates:")
        for i, result in enumerate(similar_results, 1):
            print(f"    {i}. {result.payload['title'][:60]}... (score: {result.score:.3f})")

        # Step 4: Compare with each similar news
        for result in similar_results:
            old_title = result.payload["title"]
            old_timestamp = datetime.fromisoformat(result.payload["run_timestamp"])
            similarity_score = result.score

            print(f"\n  🔎 Comparing with: {old_title[:60]}...")

            # Stage 1: Check story arc
            arc_result = await check_story_arc(title, old_title)
            print(f"     Stage 1 (Story Arc): {arc_result['is_same_arc']}")
            print(f"     Reason: {arc_result['explanation']}")

            if not arc_result["is_same_arc"]:
                print(f"     ❌ Not same story arc - skipping")
                continue

            # Fetch full key points for old news from all_news list
            old_news_full = next((n for n in all_news if n["title"] == old_title), None)
            if not old_news_full:
                print(f"     ⚠️  Could not find full data for old news")
                continue

            # Stage 2: Check event deduplication
            dedup_result = await check_event_dedup(
                title, news["key_points"],
                old_title, old_news_full["key_points"],
                timestamp, old_timestamp
            )
            print(f"     Stage 2 (Event Dedup): Same={dedup_result['is_same_event']}, Type={dedup_result['relationship_type']}")
            print(f"     Reason: {dedup_result['explanation']}")

            # Only create relationship if it's a sequel (new development)
            # Skip if it's a remake (same event)
            if dedup_result["is_same_event"]:
                print(f"     ⚠️  Same event instance - not creating thread link")
                continue

            # Create relationship in Neo4j
            old_node_id = news_nodes.get(old_title)
            if old_node_id:
                await create_thread_relationship(
                    node_id, old_node_id,
                    similarity_score,
                    dedup_result["relationship_type"],
                    dedup_result["explanation"]
                )
                total_relationships += 1
                print(f"     ✅ Created RELATED_THREAD: {node_id[:8]} -> {old_node_id[:8]}")

                # If the related items are on different calendar dates, also create a
                # directional SUCCEEDS relationship from the newer item to the older.
                if timestamp.date() != old_timestamp.date():
                    if timestamp >= old_timestamp:
                        newer_id, older_id = node_id, old_node_id
                    else:
                        newer_id, older_id = old_node_id, node_id
                    days_apart = abs((timestamp.date() - old_timestamp.date()).days)
                    await create_succeeds_relationship(newer_id, older_id, days_apart)
                    total_succeeds += 1
                    print(f"     ✅ Created SUCCEEDS: {newer_id[:8]} -> {older_id[:8]} (days_apart={days_apart})")
            else:
                print(f"     ⚠️  Old news node not found in cache")

    # Summary
    print(f"\n{'=' * 80}")
    print("✅ THREADING PIPELINE COMPLETE")
    print(f"{'=' * 80}")
    print(f"Total news processed:     {len(all_news)}")
    print(f"Total relationships:      {total_relationships}")
    print(f"Total succeeds links:     {total_succeeds}")
    print(f"{'=' * 80}\n")


async def main(alert_id: str, entity_id: str):
    """Main entry point"""
    try:
        await process_threading_pipeline(alert_id, entity_id)
    finally:
        await neo4j_driver.close()
        if _AZURE_HTTPX_CLIENT is not None:
            await _AZURE_HTTPX_CLIENT.aclose()


if __name__ == "__main__":
    # Default values
    ALERT_ID = "4e6cb2db-d134-48f8-a45e-f425b85a8800"
    ENTITY_ID = "c348ceb2-2d02-4e9c-b4ec-24b2872e8e37"

    # Allow command line arguments
    if len(sys.argv) > 1:
        ALERT_ID = sys.argv[1]
    if len(sys.argv) > 2:
        ENTITY_ID = sys.argv[2]

    asyncio.run(main(ALERT_ID, ENTITY_ID))
