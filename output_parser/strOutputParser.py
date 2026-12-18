from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-flash-latest")

#prompt1

template1 = PromptTemplate(
    template= 'write a detailed report on {topic}',
    input_variables=['topic']
)


#2nd prompt 

template2 = PromptTemplate(
    template= 'write a 5 line summary on {text}',
    input_variables=['text']
)

parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({
    'topic': 'Artificial Intelligence'
})

print(result)