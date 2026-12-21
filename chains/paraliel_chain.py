from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-flash-latest")

prompt1 = PromptTemplate(
    template='Generate short and simple nots from the following \n {text}',
    input_variables=['text']
    )
prompt2 = PromptTemplate(
    template='Generate 5 short question and ans from the following \n {text}',
    input_variables=['text']
    )

prompt3 = PromptTemplate(
    template='Merge the provided notes and quiz into a single document \n notes -> {notes} quiz-> {quiz}',
    input_variables=['notes', 'quiz']
    )

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'notes': prompt1 | model | parser,
    'quiz': prompt2 | model | parser
})

merge_chain = prompt3 | model | parser

chain = parallel_chain | merge_chain

text = """
Artificial Intelligence (AI) is a branch of computer science that focuses on developing machines and software capable of performing tasks that normally require human intelligence. These tasks include learning, problem-solving, decision-making, language understanding, and image recognition. AI is widely used in healthcare, education, finance, transportation, and entertainment. Technologies such as machine learning, deep learning, and natural language processing enable computers to analyse large amounts of data and generate useful insights. AI-powered applications like ChatGPT, virtual assistants, and recommendation systems are transforming everyday life. As AI continues to evolve, it offers opportunities while raising ethical and privacy concerns.
"""

result = chain.invoke({'text': text})

print(result)

chain.get_graph().print_ascii()