"""
Thread Maintenance Pipeline (v2)

Goal:
- Maintain a clean graph by linking each News item to a higher-level Thread node.
- Compare New Article -> Active Thread Summaries (instead of New -> Old Articles).
- Update rolling thread summary + vector embedding incrementally.

Graph:
(:News)-[:BELONGS_TO]->(:Thread)
Optional reading order inside a thread:
(:News)-[:SUCCEEDS]->(:News)  (newer -> older, within same thread)
"""

import asyncio
import asyncpg
import cohere
import json
import os
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import httpx
from dotenv import load_dotenv
from neo4j import AsyncGraphDatabase
from openai import AsyncAzureOpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, PointStruct, VectorParams


# Import POC config
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)
import poc_config


load_dotenv()


MATCH_THREAD_PROMPT = """You are a news analyst maintaining story threads for a single company/entity.

You will be given ONE new article and a list of existing ACTIVE threads (each has a thread_id, title, and summary).

Task:
- Decide if the new article belongs to EXACTLY ONE of the existing threads, or if it should start a NEW thread.
- If it matches an existing thread, choose the best matching thread_id.
- If none match, respond with match_type = "new".

Return JSON with this schema:
{
  "match_type": "existing" | "new",
  "thread_id": "<thread_id or null>",
  "confidence": 0.0-1.0,
  "explanation": "short reason"
}
"""


INITIALIZE_THREAD_PROMPT = """You are creating a new story thread from a single news update.

Task:
- Create a concise thread title (5-10 words) capturing the storyline concept.
- Write an initial thread summary (max 3 sentences) that captures the key facts.

Return JSON with this schema:
{
  "title": "string",
  "summary": "string"
}
"""


UPDATE_THREAD_PROMPT = """You are a senior editor maintaining a "Living Story" thread.
Your goal is to keep the summary concise and search-friendly.

CURRENT TITLE: {current_title}
CURRENT SUMMARY: {current_summary}

NEW UPDATE:
{new_article}

Task:
Rewrite the summary into exactly two parts (combined in one paragraph):
1. The Core Context: What is this story originally about? (e.g., "The ongoing AGR dues dispute...")
2. The Latest Development: What just happened in this update? (e.g., "Most recently, the board approved...")

Constraints:
- DISCARD intermediate details that are no longer the "latest" news.
- MAX LENGTH: 3 sentences.
- The summary must be a coherent paragraph.
- Update the title ONLY if the story scope has shifted significantly (keep it 5-10 words).

Return JSON with this schema:
{{
  "title": "string",
  "summary": "string"
}}
"""


# Shared httpx client for Azure OpenAI (avoid proxy kwarg incompatibilities).
_AZURE_HTTPX_CLIENT: Optional[httpx.AsyncClient] = None


def _get_azure_httpx_client() -> httpx.AsyncClient:
    global _AZURE_HTTPX_CLIENT
    if _AZURE_HTTPX_CLIENT is None:
        _AZURE_HTTPX_CLIENT = httpx.AsyncClient(follow_redirects=True)
    return _AZURE_HTTPX_CLIENT


def _get_azure_client() -> AsyncAzureOpenAI:
    endpoint = os.getenv("AZURE_OPENAI_4_1_MODELS_ENDPOINT", "") or poc_config.AZURE_OPENAI_ENDPOINT
    api_key = os.getenv("AZURE_OPENAI_4_1_MODELS_KEY", "") or poc_config.AZURE_OPENAI_KEY
    api_version = os.getenv("AZURE_OPENAI_4_1_MODELS_VERSION", "") or poc_config.AZURE_OPENAI_VERSION
    if not endpoint or not api_key or not api_version:
        raise ValueError(
            "Missing Azure OpenAI config. Set AZURE_OPENAI_4_1_MODELS_ENDPOINT / KEY / VERSION in your environment."
        )
    return AsyncAzureOpenAI(
        azure_endpoint=endpoint,
        api_key=api_key,
        api_version=api_version,
        http_client=_get_azure_httpx_client(),
    )


def _safe_json_loads(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except Exception:
        return {}


def _article_text_for_embedding(news: Dict[str, Any]) -> str:
    # Title + first few key points gives better signal than title alone.
    key_points = news.get("key_points") or []
    key_points = [kp for kp in key_points if isinstance(kp, str)]
    snippet = " ".join(key_points[:3])
    return f"{news.get('title','')}\n{snippet}".strip()


def _article_text_for_llm(news: Dict[str, Any]) -> str:
    title = news.get("title", "")
    key_points = news.get("key_points") or []
    key_points = [kp for kp in key_points if isinstance(kp, str)]
    if key_points:
        kp_block = "\n".join(f"- {kp}" for kp in key_points[:8])
    else:
        kp_block = "N/A"
    return f"Title: {title}\nKey points:\n{kp_block}"


def _deterministic_news_id(alert_id: str, entity_id: str, timestamp: datetime, title: str) -> str:
    # Stable across reruns, avoids duplicate nodes if you rerun the same range.
    ns = uuid.uuid5(uuid.NAMESPACE_URL, f"{alert_id}:{entity_id}")
    return str(uuid.uuid5(ns, f"{timestamp.isoformat()}::{title}"))


@dataclass
class ThreadCandidate:
    thread_id: str
    title: str
    summary: str
    status: str
    last_updated: str
    score: float


# Initialize clients
cohere_client = cohere.Client(api_key=poc_config.COHERE_API_KEY)
qdrant_client = QdrantClient(url=poc_config.QDRANT_URL, api_key=poc_config.QDRANT_API_KEY)



def get_embedding(text: str, *, input_type: str) -> List[float]:
    response = cohere_client.embed(
        texts=[text],
        model=poc_config.COHERE_MODEL,
        input_type=input_type,
    )
    return response.embeddings[0]


def ensure_thread_collection():
    collections = qdrant_client.get_collections().collections
    names = [c.name for c in collections]
    if poc_config.THREAD_COLLECTION_NAME not in names:
        qdrant_client.create_collection(
            collection_name=poc_config.THREAD_COLLECTION_NAME,
            vectors_config=VectorParams(size=poc_config.EMBEDDING_DIMENSION, distance=Distance.COSINE),
        )

    # Ensure payload indexes exist for filtering
    for field_name in ["alert_id", "entity_id", "status"]:
        try:
            qdrant_client.create_payload_index(
                collection_name=poc_config.THREAD_COLLECTION_NAME,
                field_name=field_name,
                field_schema="keyword",
            )
        except Exception:
            pass


def upsert_thread_vector(
    thread_id: str,
    summary: str,
    title: str,
    *,
    alert_id: str,
    entity_id: str,
    status: str,
    last_updated: datetime,
):
    vector = get_embedding(summary, input_type="search_document")
    payload = {
        "thread_id": thread_id,
        "title": title,
        "summary": summary,
        "status": status,
        "alert_id": alert_id,
        "entity_id": entity_id,
        "last_updated": last_updated.isoformat(),
    }
    point = PointStruct(id=thread_id, vector=vector, payload=payload)
    qdrant_client.upsert(collection_name=poc_config.THREAD_COLLECTION_NAME, points=[point])


def search_candidate_threads(
    article_embedding: List[float],
    *,
    alert_id: str,
    entity_id: str,
    top_k: int,
) -> List[ThreadCandidate]:
    results = qdrant_client.search(
        collection_name=poc_config.THREAD_COLLECTION_NAME,
        query_vector=article_embedding,
        query_filter=Filter(
            must=[
                FieldCondition(key="alert_id", match={"value": alert_id}),
                FieldCondition(key="entity_id", match={"value": entity_id}),
                FieldCondition(key="status", match={"value": "Active"}),
            ]
        ),
        limit=top_k,
    )

    candidates: List[ThreadCandidate] = []
    for r in results:
        payload = r.payload or {}
        candidates.append(
            ThreadCandidate(
                thread_id=str(payload.get("thread_id") or r.id),
                title=str(payload.get("title") or ""),
                summary=str(payload.get("summary") or ""),
                status=str(payload.get("status") or "Active"),
                last_updated=str(payload.get("last_updated") or ""),
                score=float(getattr(r, "score", 0.0) or 0.0),
            )
        )
    return candidates


async def fetch_all_news_chronologically(alert_id: str, entity_id: str) -> List[Dict[str, Any]]:
    conn = await asyncpg.connect(
        host=poc_config.POSTGRES_HOST,
        port=poc_config.POSTGRES_PORT,
        database=poc_config.POSTGRES_DB,
        user=poc_config.POSTGRES_USER,
        password=poc_config.POSTGRES_PASSWORD,
    )
    try:
        rows = await conn.fetch(
            """
            SELECT combined_result, run_timestamp
            FROM alert_runs_main
            WHERE alert_id = $1 AND entity_id = $2
            ORDER BY run_timestamp ASC
            """,
            uuid.UUID(alert_id),
            uuid.UUID(entity_id),
        )

        all_news: List[Dict[str, Any]] = []
        for row in rows:
            combined_result = row["combined_result"]
            run_timestamp = row["run_timestamp"]

            if isinstance(combined_result, str):
                combined_result = json.loads(combined_result)
            if not isinstance(combined_result, list):
                continue

            for item in combined_result:
                if isinstance(item, dict) and "title" in item:
                    all_news.append(
                        {
                            "title": item["title"],
                            "key_points": item.get("keyPoints", []),
                            "sources": item.get("sources", []),
                            "run_timestamp": run_timestamp,
                            "alert_id": alert_id,
                            "entity_id": entity_id,
                        }
                    )
        return all_news
    finally:
        await conn.close()


async def create_or_update_news_node(neo4j_driver, news: Dict[str, Any]) -> str:
    node_id = _deterministic_news_id(
        news["alert_id"], news["entity_id"], news["run_timestamp"], news["title"]
    )
    async with neo4j_driver.session(database=poc_config.NEO4J_DATABASE) as session:
        await session.run(
            """
            MERGE (n:News {id: $id})
            ON CREATE SET
              n.created_at = datetime()
            SET
              n.title = $title,
              n.alert_id = $alert_id,
              n.entity_id = $entity_id,
              n.timestamp = datetime($timestamp),
              n.key_points = $key_points,
              n.sources = $sources,
              n.updated_at = datetime()
            """,
            id=node_id,
            title=news["title"],
            alert_id=news["alert_id"],
            entity_id=news["entity_id"],
            timestamp=news["run_timestamp"].isoformat(),
            key_points=news.get("key_points", []),
            sources=news.get("sources", []),
        )
    return node_id


async def create_thread_node(
    neo4j_driver,
    thread_id: str,
    *,
    title: str,
    summary: str,
    status: str,
    alert_id: str,
    entity_id: str,
    last_updated: datetime,
):
    async with neo4j_driver.session(database=poc_config.NEO4J_DATABASE) as session:
        await session.run(
            """
            MERGE (t:Thread {thread_id: $thread_id})
            ON CREATE SET
              t.created_at = datetime()
            SET
              t.title = $title,
              t.summary = $summary,
              t.status = $status,
              t.alert_id = $alert_id,
              t.entity_id = $entity_id,
              t.last_updated = datetime($last_updated),
              t.updated_at = datetime()
            """,
            thread_id=thread_id,
            title=title,
            summary=summary,
            status=status,
            alert_id=alert_id,
            entity_id=entity_id,
            last_updated=last_updated.isoformat(),
        )


async def link_news_to_thread(neo4j_driver, news_node_id: str, thread_id: str):
    async with neo4j_driver.session(database=poc_config.NEO4J_DATABASE) as session:
        await session.run(
            """
            MATCH (n:News {id: $news_id})
            MATCH (t:Thread {thread_id: $thread_id})
            MERGE (n)-[r:BELONGS_TO]->(t)
            ON CREATE SET r.created_at = datetime()
            SET r.updated_at = datetime()
            """,
            news_id=news_node_id,
            thread_id=thread_id,
        )


async def create_succeeds_within_thread(neo4j_driver, newer_news_id: str, older_news_id: str, thread_id: str):
    async with neo4j_driver.session(database=poc_config.NEO4J_DATABASE) as session:
        await session.run(
            """
            MATCH (newer:News {id: $newer_id})-[:BELONGS_TO]->(t:Thread {thread_id: $thread_id})
            MATCH (older:News {id: $older_id})-[:BELONGS_TO]->(t)
            MERGE (newer)-[r:SUCCEEDS]->(older)
            ON CREATE SET r.created_at = datetime()
            SET r.updated_at = datetime()
            """,
            newer_id=newer_news_id,
            older_id=older_news_id,
            thread_id=thread_id,
        )


async def set_thread_status(neo4j_driver, thread_id: str, status: str):
    async with neo4j_driver.session(database=poc_config.NEO4J_DATABASE) as session:
        await session.run(
            """
            MATCH (t:Thread {thread_id: $thread_id})
            SET t.status = $status, t.updated_at = datetime()
            """,
            thread_id=thread_id,
            status=status,
        )


async def llm_choose_thread(
    azure_client: AsyncAzureOpenAI,
    *,
    news: Dict[str, Any],
    candidates: List[ThreadCandidate],
) -> Dict[str, Any]:
    article_text = _article_text_for_llm(news)
    if not candidates:
        return {"match_type": "new", "thread_id": None, "confidence": 0.0, "explanation": "no candidates"}

    threads_block = "\n\n".join(
        f"{i+1}. thread_id={c.thread_id}\nTitle: {c.title}\nSummary: {c.summary}"
        for i, c in enumerate(candidates)
    )
    user_prompt = f"""NEW ARTICLE:\n{article_text}\n\nACTIVE THREADS:\n{threads_block}\n\nReturn JSON only."""

    resp = await azure_client.chat.completions.create(
        model=poc_config.GPT5_MINI_MODEL,
        messages=[
            {"role": "system", "content": MATCH_THREAD_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        reasoning_effort="low",
    )
    return _safe_json_loads(resp.choices[0].message.content or "")


async def llm_initialize_thread(azure_client: AsyncAzureOpenAI, *, news: Dict[str, Any]) -> Dict[str, str]:
    user_prompt = f"{_article_text_for_llm(news)}\n\nReturn JSON only."
    resp = await azure_client.chat.completions.create(
        model=poc_config.GPT5_MINI_MODEL,
        messages=[
            {"role": "system", "content": INITIALIZE_THREAD_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        reasoning_effort="low",
    )
    out = _safe_json_loads(resp.choices[0].message.content or "")
    title = str(out.get("title") or news.get("title") or "").strip()
    summary = str(out.get("summary") or news.get("title") or "").strip()
    return {"title": title, "summary": summary}


async def llm_update_thread(
    azure_client: AsyncAzureOpenAI,
    *,
    current_title: str,
    current_summary: str,
    news: Dict[str, Any],
) -> Dict[str, str]:
    user_prompt = UPDATE_THREAD_PROMPT.format(
        current_title=current_title or "",
        current_summary=current_summary or "",
        new_article=_article_text_for_llm(news),
    )
    resp = await azure_client.chat.completions.create(
        model=poc_config.GPT5_MINI_MODEL,
        messages=[
            {"role": "system", "content": "Respond with JSON."},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        reasoning_effort="low",
    )
    out = _safe_json_loads(resp.choices[0].message.content or "")
    title = str(out.get("title") or current_title or "").strip()
    summary = str(out.get("summary") or current_summary or "").strip()
    return {"title": title, "summary": summary}


async def process_thread_maintenance(alert_id: str, entity_id: str, neo4j_driver):
    print("=" * 80)
    print("THREAD MAINTENANCE PIPELINE (v2)")
    print("=" * 80)
    print(f"Alert ID:  {alert_id}")
    print(f"Entity ID: {entity_id}\n")

    ensure_thread_collection()

    azure_client = _get_azure_client()

    all_news = await fetch_all_news_chronologically(alert_id, entity_id)
    print(f"✓ Found {len(all_news)} news items\n")
    if not all_news:
        return

    # Track last news per thread for SUCCEEDS chain.
    last_news_by_thread: Dict[str, Tuple[str, datetime]] = {}

    total_threads_created = 0
    total_belongs = 0
    total_succeeds = 0

    for idx, news in enumerate(all_news, 1):
        title = news["title"]
        ts: datetime = news["run_timestamp"]

        print(f"\n{'─' * 80}")
        print(f"[{idx}/{len(all_news)}] {ts} | {title[:90]}...")

        news_node_id = await create_or_update_news_node(neo4j_driver, news)

        # Embed article for thread search
        article_embed = get_embedding(_article_text_for_embedding(news), input_type="search_query")
        candidates = search_candidate_threads(
            article_embed,
            alert_id=alert_id,
            entity_id=entity_id,
            top_k=poc_config.TOP_K_THREADS,
        )

        decision = await llm_choose_thread(azure_client, news=news, candidates=candidates)
        match_type = str(decision.get("match_type") or "new").lower()
        chosen_thread_id = decision.get("thread_id")

        if match_type != "existing" or not chosen_thread_id:
            # Create new thread
            thread_id = str(uuid.uuid4())
            init = await llm_initialize_thread(azure_client, news=news)
            thread_title = init["title"] or title
            thread_summary = init["summary"] or title

            await create_thread_node(
                neo4j_driver,
                thread_id,
                title=thread_title,
                summary=thread_summary,
                status="Active",
                alert_id=alert_id,
                entity_id=entity_id,
                last_updated=ts,
            )
            upsert_thread_vector(
                thread_id,
                thread_summary,
                thread_title,
                alert_id=alert_id,
                entity_id=entity_id,
                status="Active",
                last_updated=ts,
            )
            await link_news_to_thread(neo4j_driver, news_node_id, thread_id)
            total_threads_created += 1
            total_belongs += 1
            print(f"🧵 New thread created: {thread_title} ({thread_id[:8]})")
        else:
            thread_id = str(chosen_thread_id)
            chosen = next((c for c in candidates if c.thread_id == thread_id), None)
            current_title = chosen.title if chosen else ""
            current_summary = chosen.summary if chosen else ""

            updated = await llm_update_thread(
                azure_client,
                current_title=current_title,
                current_summary=current_summary,
                news=news,
            )
            thread_title = updated["title"] or current_title
            thread_summary = updated["summary"] or current_summary

            await create_thread_node(
                neo4j_driver,
                thread_id,
                title=thread_title,
                summary=thread_summary,
                status="Active",
                alert_id=alert_id,
                entity_id=entity_id,
                last_updated=ts,
            )
            upsert_thread_vector(
                thread_id,
                thread_summary,
                thread_title,
                alert_id=alert_id,
                entity_id=entity_id,
                status="Active",
                last_updated=ts,
            )
            await link_news_to_thread(neo4j_driver, news_node_id, thread_id)
            total_belongs += 1
            print(f"🔗 Matched existing thread: {thread_title} ({thread_id[:8]})")

        # Optional: SUCCEEDS chain within the thread (newer -> previous).
        prev = last_news_by_thread.get(thread_id)
        if prev and ts.date() != prev[1].date():
            # Since we process chronologically, current is always >= prev.
            await create_succeeds_within_thread(neo4j_driver, news_node_id, prev[0], thread_id)
            total_succeeds += 1
            print(f"➡️  SUCCEEDS within thread: {news_node_id[:8]} -> {prev[0][:8]}")

        last_news_by_thread[thread_id] = (news_node_id, ts)

        # Archive stale threads relative to current timestamp (in Neo4j + Qdrant payload)
        stale_cutoff = ts - timedelta(days=poc_config.THREAD_INACTIVITY_DAYS)
        for t_id, (_, last_ts) in list(last_news_by_thread.items()):
            if last_ts < stale_cutoff:
                # Mark as archived and keep it from being retrieved as "Active" in Qdrant
                await set_thread_status(neo4j_driver, t_id, "Archived")
                # Update Qdrant payload status without changing vector
                qdrant_client.set_payload(
                    collection_name=poc_config.THREAD_COLLECTION_NAME,
                    payload={"status": "Archived"},
                    points=[t_id],
                )

    print("\n" + "=" * 80)
    print("✅ THREAD MAINTENANCE COMPLETE")
    print("=" * 80)
    print(f"News processed:           {len(all_news)}")
    print(f"Threads created:          {total_threads_created}")
    print(f"BELONGS_TO links:         {total_belongs}")
    print(f"SUCCEEDS (within thread): {total_succeeds}")
    print("=" * 80 + "\n")


async def main(alert_id: str, entity_id: str):
    neo4j_driver = AsyncGraphDatabase.driver(
        poc_config.NEO4J_URI,
        auth=(poc_config.NEO4J_USERNAME, poc_config.NEO4J_PASSWORD),
    )
    try:
        await process_thread_maintenance(alert_id, entity_id, neo4j_driver)
    finally:
        await neo4j_driver.close()
        if _AZURE_HTTPX_CLIENT is not None:
            await _AZURE_HTTPX_CLIENT.aclose()


if __name__ == "__main__":
    # Default values (override via argv)
    ALERT_ID = "9cc496c2-959f-47e6-ac91-d7a2952d95dc"
    ENTITY_ID = "14bcdd78-d1f6-4e2f-bf5d-5607289ea9ec"

    if len(sys.argv) > 1:
        ALERT_ID = sys.argv[1]
    if len(sys.argv) > 2:
        ENTITY_ID = sys.argv[2]

    asyncio.run(main(ALERT_ID, ENTITY_ID))

