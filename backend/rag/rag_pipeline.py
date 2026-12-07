"""Backwards-compatible re-exports; the implementation lives in retrieval/retriever.py."""
from retrieval.retriever import (  # noqa: F401
    COLLECTION_NAME,
    PERSIST_DIR,
    get_embedding_client,
    get_retriever,
    get_vector_store,
    paper_is_stored,
    retrieve_document,
    store_documents,
)
