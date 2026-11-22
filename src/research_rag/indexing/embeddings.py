import numpy as np
from sentence_transformers import SentenceTransformer

def load_embedding_model(model_name: str) -> SentenceTransformer:
    model = SentenceTransformer(model_name)
    return model

def embed_documents(texts: list[str], model: SentenceTransformer, batch_size: int = 32) -> np.ndarray:
    embeddings = model.encode_document(texts, batch_size = batch_size)
    return embeddings

def embed_chunk_records(chunk_records: list[dict], model: SentenceTransformer, batch_size: int = 32) -> np.ndarray:
    texts = [record["text"] for record in chunk_records]
    embeddings = embed_documents(texts, model, batch_size = batch_size)
    return embeddings

def embed_query(query: str, model: SentenceTransformer) -> np.ndarray:
    query_embedding = model.encode_query(inputs = query)
    return query_embedding
