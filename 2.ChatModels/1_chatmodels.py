from dotenv import load_dotenv
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI


llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0.7)

result = llm.invoke("What is the capital of Pakistan?")

print(result)
print(result.content)