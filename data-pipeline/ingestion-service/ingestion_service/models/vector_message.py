from pydantic import BaseModel
from typing import List
from shared_service.config import shared_settings as settings
from langchain_core.documents import Document
from shared_service.markdown_helpers import MarkdownHelper
from uuid import uuid4
from transformers import AutoTokenizer
from langchain.text_splitter import RecursiveCharacterTextSplitter

tokenizer = AutoTokenizer.from_pretrained(settings.vector_embedding_model)
splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
    tokenizer=tokenizer,
    chunk_size=settings.vector_embedding_model_input_length,
    chunk_overlap=settings.vector_embedding_model_input_length * 0.2,
)
markdown_helper = MarkdownHelper(tokenizer, splitter, settings.vector_embedding_model_input_length)

class VectorMessage(BaseModel):
    id: str
    course_name: str
    cleaned_text: str
    file_type: str

    def execute(self) -> List[Document]:
        """
        Prepare the cleaned text for vectorization.
        """
        chunks = markdown_helper.chunk_markdown(self.cleaned_text)

        return [
            Document(
                page_content=chunk,
                metadata={"course_name": self.course_name, "id": str(uuid4()), "parent_id": self.id, "file_type": self.file_type},
            ) for chunk in chunks
        ]