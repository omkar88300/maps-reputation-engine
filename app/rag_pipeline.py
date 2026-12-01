import os
import glob
import uuid
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer

load_dotenv()

COLLECTION_NAME = "brand_knowledge"
embedder = SentenceTransformer("all-MiniLM-L6-v2")
_qdrant_client = None

def get_qdrant_client() -> QdrantClient:
    global _qdrant_client
    if _qdrant_client is None:
        url = os.getenv("QDRANT_URL")
        api_key = os.getenv("QDRANT_API_KEY")
        if url and api_key and not url.startswith("your_"):
            _qdrant_client = QdrantClient(url=url, api_key=api_key)
        else:
            _qdrant_client = QdrantClient(":memory:")
    return _qdrant_client

def index_brand_docs():
    client = get_qdrant_client()
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE),
        )

    points = []
    for path in glob.glob("data/brand_knowledge/*.md"):
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        vector = embedder.encode(content).tolist()
        points.append(
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={"source": os.path.basename(path), "text": content},
            )
        )
    if points:
        client.upsert(collection_name=COLLECTION_NAME, points=points)

def retrieve_brand_context(query: str, top_k: int = 2) -> str:
    client = get_qdrant_client()
    if not client.collection_exists(COLLECTION_NAME):
        index_brand_docs()
    query_vec = embedder.encode(query).tolist()
    response = client.query_points(collection_name=COLLECTION_NAME, query=query_vec, limit=top_k)
    return "\n\n".join(hit.payload["text"] for hit in response.points)
