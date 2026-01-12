from fastapi import FastAPI,Query,Path,HTTPException
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams,Distance,models
from sentence_transformers import SentenceTransformer
from typing import List

model=SentenceTransformer("all-MiniLM-L6-v2")


client=QdrantClient(host='localhost',
             port=6333)


if client.get_collection('ayush-kotadiya'):
    client.delete_collection('ayush-kotadiya')

client.create_collection(
    collection_name='ayush-kotadiya',
    vectors_config=VectorParams(
        size=384,
        distance=Distance.COSINE

    )
)

app=FastAPI(title='qdart-crud')

@app.get('/')
def welcome():
    return {'messages':'hello welcome to qdart world'}

@app.get('/get_all')
def get_all():

    all_docs=[]
    offset_next=None

    while True:

        record,offset_next=client.scroll(
            collection_name='ayush-kotadiya',
            limit=1000,
            with_payload=True,
            with_vectors=False,
            offset=offset_next
        )

        all_docs.extend(record)

        if offset_next is None:
            break

    return  {'all docs':all_docs}

@app.post('/')
def create(docs:List[str]=Query(...,example=['we want to learn qdart vectore db'])):

    vectore=model.encode(docs)

    client.upsert(
        collection_name='ayush-kotadiya',
        points=[
            {
                'id':i+client.count('ayush-kotadiya').count,
                'vector':vectore[i],
                'payload':{'text':docs[i]}
            }for  i in range(len(docs))
        ]
    )

    return {'messages':'create successfully'}

@app.put('/update/{id}')
def update(id:int=Path(...,example=7),new_content:str=Query(...,example='hey are you build a new qdart')):

    client.overwrite_payload(
        collection_name='ayush-kotadiya',
        payload={'text':new_content},
        points=[id]
    )

    return {'messages':f' id no {id}. update successfully'}

@app.delete('/delete/{id}')
def delete(id:int=Path(...,example=9)):

    client.delete(
        collection_name='ayush-kotadiya',
        points_selector=models.PointIdsList(
            points=[id]
        )
    )

    return {'messages':f'id no {id}. delete successfully'}


@app.get('/query')
def ask_query(query:str=Query(...,example='who is ayush'),k:int=Query(...,example=3)):

    query_vectore=model.encode(query).tolist()

    result=client.query_points(
        collection_name='ayush-kotadiya',
        query=query_vectore,
        limit=k
    )

    all_result=[]

    all_result.append({
        'id':result.points[i].id,
        'score':result.points[i].score,
        'text':result.points[i].payload['text']
    }for i in range(k))

    return {'answer':all_result}