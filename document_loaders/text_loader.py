from langchain_docling.loader import DoclingLoader
# from langchain_community.document_loaders import TextLoader
loader = DoclingLoader("cricket.txt")
from langchain_google_genai import GoogleGenerativeAI, ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from dotenv import load_dotenv

load_dotenv()

prompt = PromptTemplate(
    template="Write the summery of the following cricket - \n {text}",
    input_variables=["text"]
)

model = ChatGoogleGenerativeAI(model="gemini-flash-latest")

parser = StrOutputParser()

documents = loader.load()

# print("type of docs: ", type(documents))
# print("length: ", len(documents))
# print("text: ", documents[0])
# print("page content: ", documents[0].page_content)
# print("metadata: ", documents[0].metadata)

chain = prompt | model | parser

print(chain.invoke({"text": documents[0].page_content}))