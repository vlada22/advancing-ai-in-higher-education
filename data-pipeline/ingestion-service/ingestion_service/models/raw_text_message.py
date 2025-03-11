from pydantic import BaseModel
from langchain_core.documents import Document

class RawTextMessage(BaseModel):
    id: str
    course_name: str
    cleaned_text: str
    file_type: str

    def execute(self) -> Document:
        """
        Create a Document instance from a CleanedMessage instance.
        """
        return Document(
            page_content=self.cleaned_text,
            metadata={"course_name": self.course_name, "id": self.id, "parent_id": self.id, "file_type": self.file_type},
        )