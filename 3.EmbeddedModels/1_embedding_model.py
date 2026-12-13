from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import GoogleGenerativeAIEmbeddings

embedding = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001",  output_dimensionality=768)

vector = embedding.embed_query("Islamabad is the capital of Pakistan")

print(len(vector))   # number of dimensions
print(vector[:5])    # first 5 numbers