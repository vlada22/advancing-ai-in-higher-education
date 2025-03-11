import logging
from langchain.text_splitter import CharacterTextSplitter
from shared_service.llm_provider import LLMProvider, LLMType
from knowledge_graph_service.graph_utilities import GraphUtility, CourseDocument, CourseStatistics
from langchain_community.graphs.graph_document import GraphDocument
from transformers import AutoTokenizer
from typing import List
import uuid

logger = logging.getLogger(__name__)

class GraphProvider:
    def __init__(self, tokenizer_model:str, llm_model: str, llm_type: LLMType, course_name: str, course_overview: str, chunk_size: int=8000, chunk_overlap: int=1600):
        self._llm = LLMProvider(
            tokenizer_model=tokenizer_model,
            llm_model=llm_model,
            llm_type=llm_type
        )
        self._tokenizer_model = tokenizer_model
        self._llm_type = llm_type
        self._course_name = course_name
        self._course_overview = course_overview
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._splitter = self._create_splitter()
        self._graph_utility = GraphUtility(
            course_name=course_name,
            course_overview=course_overview,
            llm=self._llm.get_llm(),
        )

    def process_document(self, document_name: str, document_content: str) -> CourseDocument:
        logger.info(f"Processing document: {document_name} for course: {self._course_name}")
        chunk_data = self._chunk_text(document_content)

        document = CourseDocument(
            id=f"document_{uuid.uuid4()}",
            name=document_name,
            chunks=[]
        )
        for pos, chunk in enumerate(chunk_data):
            document_chunk = self._graph_utility.process_document_chunk(
                position=pos,
                content_chunk=chunk,
            )
            document.chunks.append(document_chunk)
        
        return document
    
    def generate_statistics(self, documents: List[CourseDocument]) -> CourseStatistics:
        return self._graph_utility.generate_statistics(documents)


    def process_documents(self, documents: List[CourseDocument]) -> GraphDocument:
        logger.info(f"Processing documents for course: {self._course_name}")
        document = self._graph_utility.process_course_documents(
            course_documents=documents,
            threshold_similarity=0.8
        )

        return document
    
    def _chunk_text(self, text: str) -> List[str]:
        return self._splitter.split_text(text)
    
    def _create_splitter(self):
        return CharacterTextSplitter.from_tiktoken_encoder(
            model_name=self._tokenizer_model,
            chunk_size=self._chunk_size, 
            chunk_overlap=self._chunk_overlap
        ) if self._llm_type == LLMType.OPENAI else CharacterTextSplitter.from_huggingface_tokenizer(
            tokenizer=AutoTokenizer.from_pretrained(self._tokenizer_model),
            chunk_size=self._chunk_size, 
            chunk_overlap=self._chunk_overlap
        )
