from fastapi import FastAPI
import faiss
import numpy as np  
from sentence_transformers import SentenceTransformer
import warnings
warnings.filterwarnings("ignore")

model=SentenceTransformer('all-MiniLM-L6-v2')

docs = [
    'ayush join as a ai/ml intern at webelight',
    'ayush study in l.d college',
    'cpital of gujarat is gandhinagar',
    'capital of india is new delhi',
    'virat kohli is a cricketer',
    'inda won the world cup in 1983'
]


embeddings = model.encode(docs)
vectore=np.array(embeddings).astype('float32')

dim=len(embeddings[0])


index = faiss.IndexFlatL2(dim)
index.add(vectore)


query = "who is ayush"
query_embedding = model.encode([query])

result=index.search(
    query_embedding,
    k=3
)

distance,index=result


print('Query:-->',query)
for distane,index in zip(distance[0],index[0]):
    print(f'{docs[index]} \n {distane}')
    print('='*20)
