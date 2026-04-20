"""
Script 4: View News Threads from Neo4j
Query and visualize thread relationships
"""
import asyncio
from neo4j import AsyncGraphDatabase
from typing import List, Dict, Any
import sys
import poc_config


neo4j_driver = AsyncGraphDatabase.driver(
    poc_config.NEO4J_URI,
    auth=(poc_config.NEO4J_USERNAME, poc_config.NEO4J_PASSWORD)
)


async def get_all_threads(alert_id: str, entity_id: str) -> List[Dict[str, Any]]:
    """
    Get all thread chains for an alert/entity
    Returns list of threads, each with root node and depth
    """
    async with neo4j_driver.session(database=poc_config.NEO4J_DATABASE) as session:
        result = await session.run("""
            MATCH (n:News)
            WHERE n.alert_id = $alert_id AND n.entity_id = $entity_id
            OPTIONAL MATCH path = (n)-[:RELATED_THREAD*]->(root)
            WHERE NOT (root)-[:RELATED_THREAD]->()
            WITH
                COALESCE(root, n) as thread_root,
                CASE WHEN root IS NULL THEN [n] ELSE nodes(path) END as thread_nodes
            WITH thread_root, thread_nodes
            ORDER BY thread_root.timestamp ASC
            RETURN
                thread_root.id as root_id,
                thread_root.title as root_title,
                thread_root.timestamp as root_timestamp,
                [node IN thread_nodes | {
                    id: node.id,
                    title: node.title,
                    timestamp: node.timestamp
                }] as nodes,
                size(thread_nodes) as depth
        """, alert_id=alert_id, entity_id=entity_id)

        threads = []
        async for record in result:
            threads.append({
                "root_id": record["root_id"],
                "root_title": record["root_title"],
                "root_timestamp": record["root_timestamp"],
                "nodes": record["nodes"],
                "depth": record["depth"]
            })

        return threads


async def get_thread_for_news(news_id: str) -> Dict[str, Any]:
    """
    Get complete thread for a specific news item
    """
    async with neo4j_driver.session(database=poc_config.NEO4J_DATABASE) as session:
        result = await session.run("""
            MATCH path = (n:News {id: $news_id})-[:RELATED_THREAD*0..]->(root)
            WHERE NOT (root)-[:RELATED_THREAD]->()
            WITH nodes(path) as thread_nodes, relationships(path) as rels
            UNWIND range(0, size(thread_nodes)-1) as idx
            RETURN
                thread_nodes[idx].id as id,
                thread_nodes[idx].title as title,
                thread_nodes[idx].timestamp as timestamp,
                CASE WHEN idx < size(rels)
                    THEN {
                        type: type(rels[idx]),
                        similarity: rels[idx].similarity_score,
                        rel_type: rels[idx].relationship_type,
                        explanation: rels[idx].explanation
                    }
                    ELSE null
                END as relationship
            ORDER BY thread_nodes[idx].timestamp DESC
        """, news_id=news_id)

        thread = []
        async for record in result:
            thread.append({
                "id": record["id"],
                "title": record["title"],
                "timestamp": record["timestamp"],
                "relationship": record["relationship"]
            })

        return thread


async def get_statistics(alert_id: str, entity_id: str) -> Dict[str, Any]:
    """
    Get threading statistics
    """
    async with neo4j_driver.session(database=poc_config.NEO4J_DATABASE) as session:
        result = await session.run("""
            MATCH (n:News)
            WHERE n.alert_id = $alert_id AND n.entity_id = $entity_id
            OPTIONAL MATCH (n)-[r:RELATED_THREAD]->()
            RETURN
                count(DISTINCT n) as total_news,
                count(DISTINCT r) as total_relationships,
                count(DISTINCT CASE WHEN NOT (n)-[:RELATED_THREAD]->() THEN n END) as isolated_news
        """, alert_id=alert_id, entity_id=entity_id)

        stats = await result.single()
        return {
            "total_news": stats["total_news"],
            "total_relationships": stats["total_relationships"],
            "isolated_news": stats["isolated_news"]
        }


def display_threads(threads: List[Dict[str, Any]]):
    """Display threads in a readable format"""
    if not threads:
        print("\n❌ No threads found")
        return

    print(f"\n{'=' * 100}")
    print(f"FOUND {len(threads)} THREAD(S)")
    print(f"{'=' * 100}\n")

    for idx, thread in enumerate(threads, 1):
        depth = thread["depth"]
        root_title = thread["root_title"]
        root_timestamp = thread["root_timestamp"]

        print(f"{'─' * 100}")
        print(f"THREAD #{idx} | Depth: {depth} news items")
        print(f"{'─' * 100}")
        print(f"🌱 ROOT: {root_title}")
        print(f"   📅 {root_timestamp}\n")

        if depth > 1:
            print("   Timeline:")
            for i, node in enumerate(reversed(thread["nodes"]), 1):
                print(f"   {i}. [{node['timestamp']}] {node['title']}")

        print()


async def main_view_all(alert_id: str, entity_id: str):
    """View all threads"""
    print("=" * 100)
    print("NEWS THREADS VIEWER")
    print("=" * 100)
    print(f"\nAlert ID:  {alert_id}")
    print(f"Entity ID: {entity_id}\n")

    # Get statistics
    print("📊 Fetching statistics...")
    stats = await get_statistics(alert_id, entity_id)
    print(f"   Total news items:      {stats['total_news']}")
    print(f"   Total relationships:   {stats['total_relationships']}")
    print(f"   Isolated news:         {stats['isolated_news']}")

    # Get all threads
    print("\n🔍 Fetching threads...")
    threads = await get_all_threads(alert_id, entity_id)

    # Display threads
    display_threads(threads)

    print(f"{'=' * 100}\n")


async def main():
    """Main entry point"""
    ALERT_ID = "4e6cb2db-d134-48f8-a45e-f425b85a8800"
    ENTITY_ID = "c348ceb2-2d02-4e9c-b4ec-24b2872e8e37"

    # Allow command line arguments
    if len(sys.argv) > 1:
        ALERT_ID = sys.argv[1]
    if len(sys.argv) > 2:
        ENTITY_ID = sys.argv[2]

    try:
        await main_view_all(ALERT_ID, ENTITY_ID)
    finally:
        await neo4j_driver.close()


if __name__ == "__main__":
    asyncio.run(main())
