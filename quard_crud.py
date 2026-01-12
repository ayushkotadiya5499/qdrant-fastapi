from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams,Distance,QueryRequest,models
from sentence_transformers import SentenceTransformer

model=SentenceTransformer("all-MiniLM-L6-v2")

client=QdrantClient(host="localhost", port=6333)



docs = [
    "machine learning is a subset of artificial intelligence.",
    "python is a popular programming language for data science.",
    "chroma is an open-source embedding database.",
    "capital of india is new delhi.",
    "india has 29 states and 8 union territories."
]

vector=model.encode(docs).tolist()


if client.get_collection('ayush'):
    client.delete_collection('ayush')

client.create_collection(collection_name='ayush',
                         vectors_config=VectorParams(size=384,
                                      distance=Distance.COSINE))

client.upsert(
    collection_name='ayush',
    points=[
        {
            'id':i,
            'vector':vector[i],
            'payload':{'text':docs[i]}
        } for i in range(len(docs))
    ]
)


query='who is ayush'
query_embedding=model.encode(query).tolist()

result=client.query_points(
    collection_name='ayush',
    query=query_embedding,
    limit=3
)

print(result)

print("="*20)

for i in range(3):
    print(result.points[i].score)
    print(result.points[i].payload['text'])

add_docs=[
    'now future is ai/ml',
    'google made gemini',
    'openai made chatgpt',
    'ayush comes from gondal',
    'ayush pass collage',
    'gondal is good city',
    'human body require water',
    'folow 365 mission',
    'work hard for achivw your why-what-how part'
]   

add_doc_vetore=model.encode(add_docs).tolist()

client.upsert(
    collection_name='ayush',
    points=[
        {'id':client.count('ayush').count+i,
         'vector':add_doc_vetore[i],
         'payload':{'text':add_docs[i]}
         } for i in range(len(add_docs))
    ]
)


client.delete(
    collection_name='ayush',
    points_selector=models.PointIdsList(
        points=[5,2,9]
    )
)


client.delete(
    collection_name='ayush',
    points_selector=models.PointIdsList(
        points=[3,6]
    )
)

client.overwrite_payload(
    collection_name='ayush',
    payload={'text':'ayush score 99.69 in 10'},
    points=[10]
)

client.delete(
    collection_name='ayush',
    points_selector=models.PointIdsList(
        points=[11]
    )
)

client.overwrite_payload(
    collection_name='ayush',
    payload={'text':'second ayush supprt 365 mission'},
    points=[12]
)

print(client.get_collection('ayush').model_dump())


def fetch_all():

    next_offset=None
    all_docs=[]


    while True:
        records,next_offset=client.scroll(
            collection_name='ayush',
            limit=1000,
            with_payload=True,
            with_vectors=False,
            offset=next_offset

        )

        all_docs.extend(records)

        if next_offset is None:
            break

    return all_docs


print(fetch_all())