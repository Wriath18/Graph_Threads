"""
Script 1: Ingest News Titles to Qdrant
Fetches news from alert_runs_main and stores title embeddings in Qdrant
"""
import asyncio
import asyncpg
import cohere
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from typing import List, Dict, Any
import uuid
from datetime import datetime
import poc_config

QDRANT_URL = "https://YOUR_QDRANT_HOST"
QDRANT_API_KEY = "YOUR_QDRANT_API_KEY"

DB_HOST="YOUR_POSTGRES_HOST"
DB_USER="YOUR_POSTGRES_USER"
DB_PORT=5432
DB_NAME="alerts_production"
DB_PASSWORD="YOUR_POSTGRES_PASSWORD"

# Initialize clients
cohere_client = cohere.Client(api_key=poc_config.COHERE_API_KEY)
qdrant_client = QdrantClient(
    url=poc_config.QDRANT_URL,
    api_key=poc_config.QDRANT_API_KEY
)


def create_collection_if_not_exists():
    """Create Qdrant collection for news threads with payload indexes"""
    collections = qdrant_client.get_collections().collections
    collection_names = [col.name for col in collections]

    if poc_config.COLLECTION_NAME not in collection_names:
        print(f"Creating collection: {poc_config.COLLECTION_NAME}")
        qdrant_client.create_collection(
            collection_name=poc_config.COLLECTION_NAME,
            vectors_config=VectorParams(
                size=poc_config.EMBEDDING_DIMENSION,
                distance=Distance.COSINE
            )
        )
        print(f"✓ Collection created successfully")
        
        # Create payload indexes for filtering
        print(f"Creating payload indexes...")
        qdrant_client.create_payload_index(
            collection_name=poc_config.COLLECTION_NAME,
            field_name="alert_id",
            field_schema="keyword"
        )
        print(f"✓ Created index for alert_id")
        
        qdrant_client.create_payload_index(
            collection_name=poc_config.COLLECTION_NAME,
            field_name="entity_id",
            field_schema="keyword"
        )
        print(f"✓ Created index for entity_id")
    else:
        print(f"✓ Collection {poc_config.COLLECTION_NAME} already exists")
        
        # Ensure indexes exist even if collection exists
        try:
            qdrant_client.create_payload_index(
                collection_name=poc_config.COLLECTION_NAME,
                field_name="alert_id",
                field_schema="keyword"
            )
            print(f"✓ Created/verified index for alert_id")
        except Exception as e:
            if "already exists" in str(e).lower():
                print(f"✓ Index for alert_id already exists")
            else:
                print(f"⚠️  Warning creating alert_id index: {e}")
        
        try:
            qdrant_client.create_payload_index(
                collection_name=poc_config.COLLECTION_NAME,
                field_name="entity_id",
                field_schema="keyword"
            )
            print(f"✓ Created/verified index for entity_id")
        except Exception as e:
            if "already exists" in str(e).lower():
                print(f"✓ Index for entity_id already exists")
            else:
                print(f"⚠️  Warning creating entity_id index: {e}")


def get_embedding(text: str) -> List[float]:
    """Generate embedding for text using Cohere"""
    response = cohere_client.embed(
        texts=[text],
        model=poc_config.COHERE_MODEL,
        input_type="search_document"  # Use search_document for indexing
    )
    return response.embeddings[0]


async def fetch_news_from_db(alert_id: str, entity_id: str) -> List[Dict[str, Any]]:
    """
    Fetch ALL combined_result entries from alert_runs_main for given alert_id and entity_id

    Returns:
        List of dicts with keys: combined_result (list), run_timestamp (datetime)
    """
    # Create database connection
    conn = await asyncpg.connect(
        host=DB_HOST,
        port=DB_PORT,
        database=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD
    )

    try:
        # Query alert_runs_main for ALL runs of the specific alert_id and entity_id
        query = """
            SELECT combined_result, run_timestamp
            FROM alert_runs_main
            WHERE alert_id = $1 AND entity_id = $2
            ORDER BY run_timestamp DESC
        """

        rows = await conn.fetch(query, uuid.UUID(alert_id), uuid.UUID(entity_id))

        if not rows:
            raise ValueError(f"No data found for alert_id={alert_id}, entity_id={entity_id}")

        return [
            {
                "combined_result": row["combined_result"],
                "run_timestamp": row["run_timestamp"]
            }
            for row in rows
        ]

    finally:
        await conn.close()


def extract_titles_from_combined_result(combined_result: List[Dict]) -> List[Dict[str, str]]:
    """
    Extract titles from combined_result JSON array

    Returns:
        List of dicts with 'title' key
    """
    import json

    # asyncpg returns JSONB as a string, so we need to parse it
    if isinstance(combined_result, str):
        combined_result = json.loads(combined_result)

    # Validate it's a list
    if not isinstance(combined_result, list):
        print(f"❌ ERROR: combined_result is not a list, it's {type(combined_result)}")
        return []

    # Extract titles from each item
    titles = []
    for item in combined_result:
        if isinstance(item, dict) and "title" in item:
            titles.append({"title": item["title"]})

    return titles


def ingest_to_qdrant(
    titles: List[Dict[str, str]],
    alert_id: str,
    entity_id: str,
    run_timestamp: datetime
):
    """
    Generate embeddings for titles and store in Qdrant with metadata
    """
    points = []

    print(f"\n📝 Processing {len(titles)} titles...")

    for idx, item in enumerate(titles):
        title = item["title"]

        # Generate embedding
        print(f"  [{idx + 1}/{len(titles)}] Generating embedding for: {title[:80]}...")
        embedding = get_embedding(title)

        # Create point with metadata
        point = PointStruct(
            id=str(uuid.uuid4()),  # Generate unique ID for each vector
            vector=embedding,
            payload={
                "title": title,
                "alert_id": alert_id,
                "entity_id": entity_id,
                "run_timestamp": run_timestamp.isoformat(),
                "ingested_at": datetime.utcnow().isoformat()
            }
        )
        points.append(point)

    # Batch upsert to Qdrant
    print(f"\n🚀 Uploading {len(points)} vectors to Qdrant...")
    qdrant_client.upsert(
        collection_name=poc_config.COLLECTION_NAME,
        points=points
    )
    print(f"✓ Successfully uploaded {len(points)} vectors")


async def main(alert_id: str, entity_id: str):
    """
    Main function to ingest news titles to Qdrant
    """
    print("=" * 70)
    print("NEWS THREADING POC - INGESTION SCRIPT")
    print("=" * 70)
    print(f"\nAlert ID:  {alert_id}")
    print(f"Entity ID: {entity_id}")
    print()

    # Validate configuration
    poc_config.validate_config()

    # Create collection if needed
    create_collection_if_not_exists()

    # Fetch news from database
    print(f"\n📥 Fetching ALL historical data from alert_runs_main...")
    all_runs = await fetch_news_from_db(alert_id, entity_id)

    print(f"✓ Found {len(all_runs)} historical runs")

    # Process each run
    total_titles = 0
    for idx, run_data in enumerate(all_runs, 1):
        combined_result = run_data["combined_result"]
        run_timestamp = run_data["run_timestamp"]

        # Extract titles from this run
        titles = extract_titles_from_combined_result(combined_result)

        if titles:
            print(f"\n📝 Processing run {idx}/{len(all_runs)} (timestamp: {run_timestamp})")
            print(f"   Extracted {len(titles)} titles from this run")

            # Ingest to Qdrant
            ingest_to_qdrant(titles, alert_id, entity_id, run_timestamp)
            total_titles += len(titles)
        else:
            print(f"\n⚠️  Run {idx}/{len(all_runs)} (timestamp: {run_timestamp}) - No titles found, skipping")

    print(f"\n✅ Total titles ingested: {total_titles} from {len(all_runs)} runs")

    # Show collection stats
    collection_info = qdrant_client.get_collection(poc_config.COLLECTION_NAME)
    print(f"\n📊 Collection Stats:")
    print(f"   Total vectors in collection: {collection_info.points_count}")

    print("\n" + "=" * 70)
    print("✅ INGESTION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    # Default values (can be changed via command line arguments)
    ALERT_ID = "4e6cb2db-d134-48f8-a45e-f425b85a8800"
    ENTITY_ID = "c348ceb2-2d02-4e9c-b4ec-24b2872e8e37"

    # Allow command line arguments
    import sys
    if len(sys.argv) > 1:
        ALERT_ID = sys.argv[1]
    if len(sys.argv) > 2:
        ENTITY_ID = sys.argv[2]

    # Run the async main function
    asyncio.run(main(ALERT_ID, ENTITY_ID))
