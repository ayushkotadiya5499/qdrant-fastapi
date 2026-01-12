from fastapi import FastAPI,Query
import chromadb
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams,Distance

model=SentenceTransformer('all-MiniLM-L6-v2')

app=FastAPI()

docs = [
    'ayush join as a ai/ml intern at webelight',
    'ayush study in l.d college',
    'cpital of gujarat is gandhinagar',
    'capital of india is new delhi',
    'virat kohli is a cricketer',
    'inda won the world cup in 1983'
]


embedding=model.encode(docs)
client=chromadb.HttpClient(host="localhost", port=8000)
collection = client.get_collection(name="my_collection")
collection.add(
    embeddings=embedding,
    documents=docs,
    ids=[f'doc_{i}' for i in range(len(docs))]
)


@app.get('/chroma_query')
def chroma_query(query:str=Query(..., example="who is ayush"), k:int=Query(...,example=3)):


    query_embedding = model.encode([query])

    result = collection.query(
        query_embeddings=query_embedding,
        n_results=k
    )

    id = result['ids'][0]
    documents = result['documents'][0]
    distance = result['distances'][0]

    final_result = []
    for id, do, dist in zip(id, documents, distance):
        final_result.append({
            'id': id,
            'document': do,
            'distance': dist
        })

    return {'response': final_result}

dim=len(embedding[0])
vectore=np.array(embedding).astype('float32')
index=faiss.IndexFlatL2(dim)
index.add(vectore)

@app.get('/faiss_query')
def faiss_query(query:str=Query(..., example="who is ayush"), k:int=Query(...,example=3)):

    

    query_embedding=model.encode([query]).astype('float32')
    result=index.search(
        query_embedding,k=k
    )

    distance,ind=result

    final_result=[]
    for distance,inds in zip(distance[0],ind[0]):
        final_result.append({
            'ditance':float(distance),
            'doc':docs[int(inds)]
        })

    return {'response':final_result}

@app.get('/faiss_query_cosine')
def faiss_query(query:str=Query(..., example="who is ayush"), k:int=Query(...,example=3)):

    

    query_embedding=model.encode([query]).astype('float32')
    faiss.normalize_L2(query_embedding)
    result=index.search(
        query_embedding,k=k
    )

    distance,ind=result

    final_result=[]
    for distance,inds in zip(distance[0],ind[0]):
        final_result.append({
            'ditance':float(distance),
            'doc':docs[int(inds)]
        })

    return {'response':final_result}

#-------------------------------------------------



@app.get('/qdart_quey')
def get_qdart(query:str=Query(...,example='who is ayush'),k:int=Query(...,example=3)):
    qclient=QdrantClient(host='localhost',port=6333)

    if qclient.get_collection('test-collection'):
        qclient.delete_collection('test-collection')

    qclient.create_collection(
        collection_name='test-collection',
        vectors_config=VectorParams(
            size=384,
            distance=Distance.COSINE,

        )

    )

    vectore=model.encode(docs).tolist()

    qclient.upsert(
        collection_name='test-collection',
        points=[{
            'id':i,
            'vector':vectore[i],
            'payload':{'text':docs[i]}
        }
        for i in range(len(docs))
        ]
    )


    query_embedding=model.encode(query).tolist()

    result=qclient.query_points(
        collection_name='test-collection',
        query=query_embedding,
        limit=k
    )

    final_result=[]

    final_result.append({
        'id':result.points[i].id,
        'vector':result.points[i].vector,
        'score':result.points[i].score,
        'text':result.points[i].payload['text']
    } for i in range(k))
    
    return {'response':final_result}



