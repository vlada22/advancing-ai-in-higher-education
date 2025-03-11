import logging
import time
from shared_service.llm_provider import LLMType
from shared_service.qdrant_connector import QdrantConnector, QdrantDataType
from knowledge_graph_service.graph_provider import GraphProvider
from langchain_community.graphs.graph_document import GraphDocument
from langchain_community.graphs import Neo4jGraph
from knowledge_graph_service.config import graph_settings
from knowledge_graph_service.graph_utilities import CourseStatistics
from qdrant_client import models
from typing import Tuple

logger = logging.getLogger(__name__)

class GraphGenerator:
    """
    Generate the knowledge graph for the course materials.
    The materials are taken from the Qdrant database.
    """
    def __init__(self, tokenizer_model:str, llm_model: str, llm_type: LLMType):
        self._tokenizer_model = tokenizer_model
        self._llm_model = llm_model
        self._llm_type = llm_type
        self._data_context = QdrantConnector()
        self._graph = Neo4jGraph(
            url=graph_settings.neo4j_url,
            username=graph_settings.neo4j_user,
            password=graph_settings.neo4j_password,
            enhanced_schema=True
        )

    def save_graph(self, graph_document: GraphDocument) -> None:
        """
        Save the generated knowledge graph to the Neo4j database.
        """
        self._graph.add_graph_documents([graph_document])

    def generate_graph(self, course_name: str, chunk_size: int=8000, chunk_overlap: int=1600) -> Tuple[GraphDocument, CourseStatistics]:
        """
        Generate the knowledge graph for the course materials.
        This method processes the course materials and generates a GraphDocument object that can be used to build the knowledge graph.
        """
        # There is only one overview file for the course
        overview_record, _ = self._data_context.scroll_collection(
            data_type=QdrantDataType.PAYLOAD,
            collection_name="raw_data",
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="metadata.course_name",
                        match=models.MatchValue(
                            value=course_name
                        )
                    ),
                    models.FieldCondition(
                        key="metadata.file_type",
                        match=models.MatchValue(
                            value="overview"
                        )
                    )
                ]
            ),
            limit=1
        )

        if not overview_record:
            raise ValueError("No overview file found for the course")
        
        course_overview = overview_record[0].payload["page_content"]

        # Initialize the graph provider
        self._graph_provider = GraphProvider(
            tokenizer_model=self._tokenizer_model,
            llm_model=self._llm_model,
            llm_type=self._llm_type,
            course_name=course_name,
            course_overview=course_overview,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        course_documents = []
        
        scroll_id=None
        counter_success = 0
        counter_fail = 0
        while True:
            documents, scroll_id = self._data_context.scroll_collection(
            data_type=QdrantDataType.PAYLOAD,
            collection_name="raw_data",
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="metadata.course_name",
                        match=models.MatchValue(
                            value=course_name
                        )
                    ),
                    models.FieldCondition(
                        key="metadata.file_type",
                        match=models.MatchValue(
                            value="lecture"
                        )
                    )
                ]
            ),
            limit=5,
            offset=scroll_id
            )

            if not documents:
                raise ValueError("No course materials found for the course")

            for document in documents:
                document_text = document.payload["page_content"]
                try:
                    doc = self._graph_provider.process_document(
                        document_name=document.id,
                        document_content=document_text,
                    )

                    course_documents.append(doc)

                    counter_success += 1
                    logger.info(f"Generated dataset size: {counter_success}")
                except Exception as e:
                    counter_fail += 1
                    logger.error(f"Error generating dataset for course materials: {e}")
                    #time.sleep(10)
                    raise e
                
            if not scroll_id:
                break

        logger.info(f"Success: {counter_success}, Fail: {counter_fail}, Total: {counter_success + counter_fail}")

        statistics = self._graph_provider.generate_statistics(course_documents)
        graph_document = self._graph_provider.process_documents(course_documents)

        return graph_document, statistics
