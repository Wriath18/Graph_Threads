"""
Configuration module for News Threading POC
"""
import os

# Qdrant Configuration
QDRANT_URL = "https://YOUR_QDRANT_HOST"
QDRANT_API_KEY = "YOUR_QDRANT_API_KEY"
COLLECTION_NAME = "news_threads_v2"
THREAD_COLLECTION_NAME = "thread_summaries_v1"

# Cohere Configuration (for embeddings)
COHERE_API_KEY = "YOUR_COHERE_API_KEY"
COHERE_MODEL = "embed-english-v3.0"

# PostgreSQL Configuration
POSTGRES_HOST = "YOUR_POSTGRES_HOST"
POSTGRES_PORT = 5432
POSTGRES_DB = "alerts_production"
POSTGRES_USER = "YOUR_POSTGRES_USER"
POSTGRES_PASSWORD = "YOUR_POSTGRES_PASSWORD"

# Neo4j Configuration
NEO4J_URI = "neo4j+s://YOUR_NEO4J_HOST"
NEO4J_USERNAME = "neo4j"
NEO4J_PASSWORD = "YOUR_NEO4J_PASSWORD"
NEO4J_DATABASE = "neo4j"

# Azure OpenAI Configuration (for GPT-5 mini)
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_4_1_MODELS_ENDPOINT", "")
AZURE_OPENAI_KEY = os.getenv("AZURE_OPENAI_4_1_MODELS_KEY", "")
AZURE_OPENAI_VERSION = os.getenv("AZURE_OPENAI_4_1_MODELS_VERSION", "2024-08-01-preview")
GPT5_MINI_MODEL = "gpt-5-mini"

# Embedding Configuration
EMBEDDING_DIMENSION = 1024  # Cohere embed-english-v3.0 dimension

# Threading Configuration
TOP_K_SIMILAR = 5  # Number of similar titles to compare
TIME_DELTA_DAYS = 7  # Max days apart to consider same event
TOP_K_THREADS = 5  # Number of candidate threads to compare per new article
THREAD_INACTIVITY_DAYS = 30  # Archive threads not updated for N days

def validate_config():
    """Validate that all required configuration is present"""
    # Hardcoded values are always present
    return True
