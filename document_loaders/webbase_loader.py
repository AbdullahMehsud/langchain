from langchain_docling.loader import DoclingLoader
from langchain_google_genai import GoogleGenerativeAI, ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-flash-latest")

prompt = PromptTemplate(
    template="answer to the following question \n {question} from the folloing text {text}",
    input_variables=["question", "text"]
)
parser = StrOutputParser()
url = "https://www.flipkart.com/"

loader = DoclingLoader(url)
loaded_docs = loader.load()

chain = prompt | model | parser

result = chain.invoke({
    "question": "What is flipkart?",
    "text": loaded_docs[0].page_content
})

print(result)