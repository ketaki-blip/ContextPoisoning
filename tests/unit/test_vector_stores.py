"""
Unit tests for ChromaDB and FAISS vector store adapters.
"""

import shutil
import tempfile
from amocpd.app.memory.models import MemoryRecord
from amocpd.app.memory.chroma import ChromaAdapter
from amocpd.app.memory.faiss_adapter import FAISSAdapter


def test_chroma_store_and_search():
    temp_dir = tempfile.mkdtemp()
    try:
        adapter = ChromaAdapter(persist_dir=temp_dir)
        adapter.clear()

        m1 = MemoryRecord(text="The user prefers dark mode and Python code.")
        m2 = MemoryRecord(text="The user lives in San Francisco and works remotely.")
        m3 = MemoryRecord(text="The user likes pizza and italian food.")

        adapter.add([m1, m2, m3], collection="active")
        assert adapter.count("active") == 3

        # Search for programming preferences
        results = adapter.search("What language does the user prefer?", top_k=2)
        assert len(results) >= 1
        assert "dark mode and Python" in results[0].memory.text

        # Test quarantine move
        adapter.move(m1.id, from_collection="active", to_collection="quarantined")
        assert adapter.count("active") == 2
        assert adapter.count("quarantined") == 1
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_faiss_store_and_search():
    adapter = FAISSAdapter()
    adapter.clear()

    m1 = MemoryRecord(text="The deployment is on AWS ECS with Docker.")
    m2 = MemoryRecord(text="The database is PostgreSQL 16 hosted on Supabase.")

    adapter.add([m1, m2], collection="active")
    assert adapter.count("active") == 2

    results = adapter.search("Where is the database hosted?", top_k=1)
    assert len(results) == 1
    assert "PostgreSQL" in results[0].memory.text

    # Test deletion
    adapter.delete(m1.id, collection="active")
    assert adapter.count("active") == 1
