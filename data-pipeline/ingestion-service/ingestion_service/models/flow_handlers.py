from ingestion_service.models.md_message import MdMessage
from ingestion_service.models.cleaned_message import CleanedMessage
from ingestion_service.models.raw_text_message import RawTextMessage
from ingestion_service.models.vector_message import VectorMessage
from langchain_core.documents import Document
from typing import List

class PdfMessageHandler:
    @staticmethod
    def handle_message(message: MdMessage) -> CleanedMessage:
        """
        Create a CleanedMessage instance from a PdfMessage instance.
        """
        return message.execute()
    
class RawDataHandler:
    @staticmethod
    def handle_message(message: CleanedMessage) -> Document:
        """
        Create a Document instance from a CleanedMessage instance.
        """
        return RawTextMessage(
            id=message.id, 
            course_name=message.course_name, 
            cleaned_text=message.cleaned_text,
            file_type=message.file_type).execute()
    
class ChunkingHandler:
    @staticmethod
    def handle_message(message: CleanedMessage) -> List[Document]:
        """
        Create a list of Document instances from a CleanedMessage instance.
        """
        return VectorMessage(
            id=message.id, 
            course_name=message.course_name, 
            cleaned_text=message.cleaned_text,
            file_type=message.file_type).execute()