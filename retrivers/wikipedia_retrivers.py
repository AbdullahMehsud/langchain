from langchain_community.retrievers import WikipediaRetriever
from langchain_google_genai import GoogleGenerativeAI, ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

retriever = WikipediaRetriever(top_k=2, search_kwargs={"lang": "en"})

query = "What is the capital of France?"
docs = retriever.invoke(query)

for i, doc in enumerate(docs):
    print(f"Document {i + 1}:")
    print(doc.page_content)
    print("Metadata:", doc.metadata)
    print()
