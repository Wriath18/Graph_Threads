"""
Test script to verify Neo4j connection
"""
import asyncio
from neo4j import AsyncGraphDatabase
import poc_config

async def test_connection():
    """Test Neo4j connection"""
    print("=" * 70)
    print("NEO4J CONNECTION TEST")
    print("=" * 70)
    print(f"\nURI:      {poc_config.NEO4J_URI}")
    print(f"Database: {poc_config.NEO4J_DATABASE}")
    print(f"Username: {poc_config.NEO4J_USERNAME}\n")
    
    driver = AsyncGraphDatabase.driver(
        poc_config.NEO4J_URI,
        auth=(poc_config.NEO4J_USERNAME, poc_config.NEO4J_PASSWORD)
    )
    
    try:
        print("🔌 Attempting to connect to Neo4j...")
        
        async with driver.session(database=poc_config.NEO4J_DATABASE) as session:
            # Test query
            result = await session.run("RETURN 1 as test, datetime() as timestamp")
            record = await result.single()
            
            print("✅ Connection successful!")
            print(f"\nTest query result:")
            print(f"   Test value: {record['test']}")
            print(f"   Timestamp:  {record['timestamp']}")
            
            # Get database info
            print(f"\n📊 Checking database info...")
            result = await session.run("""
                CALL dbms.components() YIELD name, versions, edition
                RETURN name, versions[0] as version, edition
            """)
            record = await result.single()
            if record:
                print(f"   Name:    {record['name']}")
                print(f"   Version: {record['version']}")
                print(f"   Edition: {record['edition']}")
            
            # Count existing nodes
            result = await session.run("MATCH (n:News) RETURN count(n) as count")
            record = await result.single()
            print(f"\n📈 Existing News nodes: {record['count']}")
        
        print("\n" + "=" * 70)
        print("✅ NEO4J IS READY TO USE")
        print("=" * 70)
        
    except Exception as e:
        print(f"\n❌ Connection failed!")
        print(f"\nError: {type(e).__name__}")
        print(f"Message: {str(e)}")
        
        print(f"\n💡 Troubleshooting steps:")
        print(f"   1. Check if Neo4j Aura instance is running")
        print(f"      - Log into https://console.neo4j.io/")
        print(f"      - Check if instance is 'Running' or 'Paused'")
        print(f"      - If paused, resume it")
        print(f"\n   2. Verify credentials in poc_config.py")
        print(f"      - URI: {poc_config.NEO4J_URI}")
        print(f"      - Username: {poc_config.NEO4J_USERNAME}")
        print(f"      - Password: {'*' * len(poc_config.NEO4J_PASSWORD)}")
        print(f"\n   3. Check IP allowlist")
        print(f"      - In Neo4j console, go to 'Connection'")
        print(f"      - Verify your current IP is allowlisted")
        print(f"\n   4. Test network connectivity")
        print(f"      - Try: curl -I {poc_config.NEO4J_URI.replace('neo4j+s://', 'https://')}")
        
        print("\n" + "=" * 70)
        
    finally:
        await driver.close()

if __name__ == "__main__":
    asyncio.run(test_connection())

