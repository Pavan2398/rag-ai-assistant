
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from functools import lru_cache

# Directory where FAISS indexes will be stored
BASE_DIR = Path(__file__).resolve().parent
FAISS_INDEX_DIR = BASE_DIR / "faiss_index"


# Initialize the embedding model once
@lru_cache(maxsize=1)
def get_embeddings():

    return HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        model_kwargs={"device": "cpu"}
    )


# Create and persist FAISS vector store
def create_vector_store(chunks):

    embeddings = get_embeddings()

    # Generate embeddings and create FAISS index
    vector_store = FAISS.from_documents(
        chunks,
        embeddings
    )

    # Save FAISS index and document mappings locally
    vector_store.save_local(str(FAISS_INDEX_DIR))

    return vector_store


# Load previously saved FAISS vector store
def load_vector_store():

    # Check whether an index already exists
    index_file = FAISS_INDEX_DIR / "index.faiss"
    metadata_file = FAISS_INDEX_DIR / "index.pkl"

    if not index_file.exists() or not metadata_file.exists():
        return None

    embeddings = get_embeddings()

    # Load the existing FAISS index
    vector_store = FAISS.load_local(
        str(FAISS_INDEX_DIR),
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vector_store
