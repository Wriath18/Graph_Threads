"""
Utility script to create Qdrant payload indexes for news threading
Run this once to create the required indexes for alert_id and entity_id
"""
from qdrant_client import QdrantClient
import poc_config

def create_payload_indexes():
    """Create payload indexes for alert_id and entity_id"""
    print("=" * 70)
    print("CREATE QDRANT PAYLOAD INDEXES")
    print("=" * 70)
    print(f"\nCollection: {poc_config.COLLECTION_NAME}\n")
    
    # Initialize Qdrant client
    qdrant_client = QdrantClient(
        url=poc_config.QDRANT_URL,
        api_key=poc_config.QDRANT_API_KEY
    )
    
    # Check if collection exists
    collections = qdrant_client.get_collections().collections
    collection_names = [col.name for col in collections]
    
    if poc_config.COLLECTION_NAME not in collection_names:
        print(f"❌ Collection {poc_config.COLLECTION_NAME} does not exist!")
        print(f"   Please run ingest_to_qdrant.py first to create the collection.")
        return False
    
    print(f"✓ Collection {poc_config.COLLECTION_NAME} exists\n")
    
    # Create index for alert_id
    print("Creating index for 'alert_id'...")
    try:
        qdrant_client.create_payload_index(
            collection_name=poc_config.COLLECTION_NAME,
            field_name="alert_id",
            field_schema="keyword"
        )
        print("✓ Created index for alert_id")
    except Exception as e:
        if "already exists" in str(e).lower():
            print("✓ Index for alert_id already exists")
        else:
            print(f"❌ Error creating alert_id index: {e}")
            return False
    
    # Create index for entity_id
    print("\nCreating index for 'entity_id'...")
    try:
        qdrant_client.create_payload_index(
            collection_name=poc_config.COLLECTION_NAME,
            field_name="entity_id",
            field_schema="keyword"
        )
        print("✓ Created index for entity_id")
    except Exception as e:
        if "already exists" in str(e).lower():
            print("✓ Index for entity_id already exists")
        else:
            print(f"❌ Error creating entity_id index: {e}")
            return False
    
    print("\n" + "=" * 70)
    print("✅ INDEX CREATION COMPLETE")
    print("=" * 70)
    return True


if __name__ == "__main__":
    create_payload_indexes()

