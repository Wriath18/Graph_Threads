"""
Script 2: Query Qdrant for Similar News Titles
Takes a user query and finds top 5 similar news titles
"""
import cohere
from qdrant_client import QdrantClient
from typing import List, Dict, Any
import poc_config


# Initialize clients
cohere_client = cohere.Client(api_key=poc_config.COHERE_API_KEY)
qdrant_client = QdrantClient(
    url=poc_config.QDRANT_URL,
    api_key=poc_config.QDRANT_API_KEY
)


def get_embedding(text: str) -> List[float]:
    """Generate embedding for text using Cohere"""
    response = cohere_client.embed(
        texts=[text],
        model=poc_config.COHERE_MODEL,
        input_type="search_query"  # Use search_query for searching
    )
    return response.embeddings[0]


def search_similar_news(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """
    Search for similar news titles in Qdrant

    Args:
        query: User search query
        top_k: Number of results to return (default: 5)

    Returns:
        List of matching results with metadata
    """
    # Generate embedding for query
    print(f"🔍 Generating embedding for query: '{query}'")
    query_embedding = get_embedding(query)

    # Search in Qdrant
    print(f"🔎 Searching Qdrant for top {top_k} similar titles...")
    results = qdrant_client.query_points(
        collection_name=poc_config.COLLECTION_NAME,
        query=query_embedding,
        limit=top_k
    ).points

    return results


def display_results(results: List[Any]):
    """Display search results in a formatted way"""
    if not results:
        print("\n❌ No results found")
        return

    print(f"\n{'=' * 100}")
    print(f"FOUND {len(results)} SIMILAR NEWS TITLES")
    print(f"{'=' * 100}\n")

    for idx, result in enumerate(results, 1):
        print(f"{'─' * 100}")
        print(f"RANK #{idx} | Similarity Score: {result.score:.4f}")
        print(f"{'─' * 100}")
        print(f"📰 Title:      {result.payload['title']}")
        print(f"🆔 Alert ID:   {result.payload['alert_id']}")
        print(f"👤 Entity ID:  {result.payload['entity_id']}")
        print(f"📅 Timestamp:  {result.payload['run_timestamp']}")
        print(f"🕐 Ingested:   {result.payload['ingested_at']}")
        print()

    print(f"{'=' * 100}\n")


def main(query: str, top_k: int = 5):
    """
    Main function to query Qdrant
    """
    print("=" * 70)
    print("NEWS THREADING POC - QUERY SCRIPT")
    print("=" * 70)
    print(f"\nQuery: {query}")
    print(f"Top K: {top_k}")
    print()

    # Validate configuration
    poc_config.validate_config()

    # Check if collection exists
    collections = qdrant_client.get_collections().collections
    collection_names = [col.name for col in collections]

    if poc_config.COLLECTION_NAME not in collection_names:
        print(f"❌ Collection '{poc_config.COLLECTION_NAME}' does not exist")
        print(f"   Please run ingest_to_qdrant.py first to create and populate the collection")
        return

    # Get collection stats
    collection_info = qdrant_client.get_collection(poc_config.COLLECTION_NAME)
    print(f"📊 Collection has {collection_info.points_count} vectors\n")

    # Search for similar news
    results = search_similar_news(query, top_k)

    # Display results
    display_results(results)


if __name__ == "__main__":
    import sys

    # Get query from command line or use default
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        # Default query
        query = input("Enter your search query: ")

    # Run the query
    main(query, top_k=5)
