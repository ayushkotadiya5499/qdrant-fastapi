from fastapi import FastAPI,Query
import chromadb
from sentence_transformers import SentenceTransformer


app = FastAPI()

docs = [
    'ayush join as a ai/ml intern at webelight',
    'ayush study in l.d college',
    'cpital of gujarat is gandhinagar',
    'capital of india is new delhi',
    'virat kohli is a cricketer',
    'inda won the world cup in 1983'
]


client = chromadb.HttpClient(host="localhost", port=8000)

collection = client.get_or_create_collection(name="my_collection")

model=SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(docs)


collection.add(
    embeddings=embeddings,
    documents=docs,
    ids=[f'doc_{i}' for i in range(len(docs))]
)


@app.get("/search/")
def search(query: str=Query(...,description="Search query",example='who is ayush'), n_results: int = Query(..., description="Number of results to return",example=3)):
    query_embedding = model.encode([query])

    result = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results
    )

    ids = result['ids'][0]
    documents = result['documents'][0]
    distances = result['distances'][0]

    results = []
    for id, doc, dist in zip(ids, documents, distances):
        results.append({
            'id': id,
            'document': doc,
            'distance': dist
        })

    return {
        'query': query,
        'results': results
    }

