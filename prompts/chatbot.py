from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import load_prompt
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from dotenv import load_dotenv
load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-flash-latest")

chat_history = [ SystemMessage("You are a helpful assistant.")]
while True:
    user_input = input("You:")
    chat_history.append(HumanMessage(user_input))
    if user_input.lower() == "exit":
        break
    else:
        result =  model.invoke(chat_history)
        chat_history.append(AIMessage(result.text))
        print("Bot: " + result.text)

print(chat_history)