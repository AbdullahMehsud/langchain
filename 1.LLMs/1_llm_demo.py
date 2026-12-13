from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import GoogleGenerativeAI


llm = GoogleGenerativeAI(model="gemini-flash-latest")

result = llm.invoke("What is the capital of Pakistan?")

print(result)