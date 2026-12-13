from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
embedding = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001",  output_dimensionality=768)

documents = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting.",
    "Babar Azam is Pakistan's top-order batsman and former captain.",
    "Shaheen Afridi is a Pakistani fast bowler.",
    "Lionel Messi is an Argentine footballer.",
]
query = "Tell me about Babar Azam"

doc_embeddings = embedding.embed_documents(documents)
querry_embedding = embedding.embed_query(query)
scores = cosine_similarity([querry_embedding], doc_embeddings)[0]
index, score = sorted(list(enumerate(scores)), key=lambda x:x[1])[-1]

print(query)
print(documents[index])
print(score)