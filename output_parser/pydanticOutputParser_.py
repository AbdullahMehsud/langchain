from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-flash-latest")


class Person(BaseModel):
    name: str = Field(description="The person's name")
    age: int = Field(gt=18, description="The person's age")
    city: str = Field(description="The person's city")

parser = PydanticOutputParser(pydantic_object=Person)

template = PromptTemplate(
    template='generate the name, age, and city of a fictional person {place} \n {format_instruction}',
    input_variables=['place'],
    partial_variables={'format_instruction': parser.get_format_instructions()}
)

# prompt = template.invoke({'place': 'pakistan'})

# result = model.invoke(prompt)

# final_output = parser.parse(result.text)
# print(final_output)

chain = template | model | parser

result = chain.invoke({
    'place': 'pakistan' 
})

print(result)