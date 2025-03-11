from langchain_community.document_loaders import PyPDFLoader
from pydantic import BaseModel
import logging
import json

logger = logging.getLogger(__name__)

class MDFile(BaseModel):
    file_contents: bytes
    course_name: str
    file_type: str

    def extract_text(self) -> str:
        """Use Langchain to extract text from the PDF."""
        try:
            text = self.file_contents.decode("utf-8")
            
            result = {
                "course_name": self.course_name,
                "file_text": text,
                "file_type": self.file_type
            }

            return json.dumps(result)

        except Exception as e:
            logger.error(f"Error extracting text from {self.file_path}: {e}")
            raise e