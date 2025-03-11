from pydantic import BaseModel, ValidationError
import re
from ingestion_service.models.cleaned_message import CleanedMessage
from uuid import uuid4

class MdMessage(BaseModel):
    course_name: str
    file_text: str
    file_type: str

    def execute(self) -> CleanedMessage:
        """
        Execute the cleaning step on the raw message.
        Returns a CleanedMessage instance.
        """
        try:
            # Replace multiple line breaks with a single line break
            text = re.sub(r'\n+', '\n', self.file_text)

            # Create and return a CleanedMessage instance
            return CleanedMessage(id=str(uuid4()), course_name=self.course_name, cleaned_text=text, file_type=self.file_type)
        except ValidationError as e:
            print(f"Validation error in cleaning: {e}")
            return None