from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(repo_id="Qwen/Qwen2.5-7B-Instruct", task="text-generation")

chat = ChatHuggingFace(llm=llm)

result = chat.invoke("What is the capital of Pakistan?")

print(result.content)