from pydantic import BaseModel

class CleanedMessage(BaseModel):
    id: str
    course_name: str
    cleaned_text: str
    file_type: str