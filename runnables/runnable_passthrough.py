from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableParallel, RunnableSequence, RunnablePassthrough

load_dotenv()

prompt = PromptTemplate(
    template="Generate a joke about {topic}",
    input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template="explain the following joke {text}",
    input_variables=["text"]
)


model = ChatGoogleGenerativeAI(model="gemini-flash-latest")
parser = StrOutputParser()

joke_gen_chain = RunnableSequence(prompt, model, parser)

parellel_chain = RunnableParallel({
    "joke": RunnablePassthrough(),
    "explanation": RunnableSequence(prompt2, model, parser)
})

final_chain = RunnableSequence(joke_gen_chain,
    parellel_chain)

result = final_chain.invoke({"topic": "Cricket"})

print(result)
