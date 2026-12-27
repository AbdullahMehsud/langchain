from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableParallel

load_dotenv()

prompt = PromptTemplate(
    template="Generate a tweet about {topic}",
    input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template="Generate a linkedin post about {topic}",
    input_variables=["topic"]
)

model = ChatGoogleGenerativeAI(model="gemini-flash-latest")
parser = StrOutputParser()


chain = RunnableParallel({
    "tweet": prompt | model | parser,
    "linkedin": prompt2 | model | parser
})

result = chain.invoke({"topic": "AI"})

print(result['tweet'])
print(result['linkedin'])