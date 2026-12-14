from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage  
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-flash-latest")

messages = [
    SystemMessage("You are a helpful assistant."), 
    HumanMessage("Hello! How are you?"),
]

result = model.invoke(messages)

messages.append(AIMessage(result.text))

print(messages)
