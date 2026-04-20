#!/bin/bash

echo "=========================================="
echo "News Threading — Setup"
echo "=========================================="
echo ""

# Check if .env exists
if [ ! -f .env ]; then
    echo "⚠️  .env file not found."
    echo ""
    echo "Creating from template..."
    cp .env.example .env
    echo "✓ .env created — please fill in your credentials before running."
    echo ""
    exit 1
fi

echo "✓ .env file found"
echo ""

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi

echo ""

# Activate and install
echo "📦 Installing dependencies..."
source venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt

echo "✓ Dependencies installed"
echo ""

echo "=========================================="
echo "✅ Setup complete!"
echo "=========================================="
echo ""
echo "Run the pipeline in order:"
echo ""
echo "  1. Verify Neo4j connection:"
echo "     python test_neo4j.py"
echo ""
echo "  2. Ingest news titles into Qdrant:"
echo "     python ingest_to_qdrant.py <alert_id> <entity_id>"
echo ""
echo "  3. Build knowledge graph threads:"
echo "     python thread_maintenance.py <alert_id> <entity_id>"
echo ""
echo "  4. View resulting threads:"
echo "     python view_threads.py <alert_id> <entity_id>"
echo ""
echo "  5. Open index.html in a browser for an interactive view."
echo ""
