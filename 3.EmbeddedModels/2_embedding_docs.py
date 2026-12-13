from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import GoogleGenerativeAIEmbeddings

embedding = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001",  output_dimensionality=768)

documents = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting.",
    "Babar Azam is Pakistan's top-order batsman and former captain.",
    "Shaheen Afridi is a Pakistani fast bowler.",
    "Lionel Messi is an Argentine footballer.",
]
# query = "Tell me about Pakistan's fast bowler"

doc_vectors = embedding.embed_documents(documents)

print(len(doc_vectors))   # number of dimensions
print(doc_vectors[0])    # first 5 numbers