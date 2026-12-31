from langchain_chroma import Chroma
# from langchain_core.vectorstores import faiss

from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings, embeddings
from langchain_core.documents import Document
from dotenv import load_dotenv
load_dotenv()
    
embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")

documents = [
    Document(page_content="Langchain helps developers build LLM applications easily."),
    Document(page_content="Chroma is vector database optimized for LLM-based search."),
    Document(page_content="Embeddings convert text into high dimensinal vectors."),
    Document(page_content="Google Generative AI provides powerful LLM models for various tasks.")]
    
vector_store = Chroma.from_documents(documents=documents, embedding=embedding_model, collection_name="langchain_docs")

retriever = vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 2, "lambda_mult": 0.1})

query = "What is Langchain?"
docs = retriever.invoke(query)

for i, doc in enumerate(docs):
    print(f"Document {i + 1}:")
    print(doc.page_content)
    print("Metadata:", doc.metadata)
    print()