from structure_output.pydaintic_demo import BaseModel
from typing import Optional
class Student(BaseModel):
    name: str
    age: Optional[int] = None
new_student = {'name': 'Abdullah Mehsud'}

student = Student(**new_student)

