import logging
from qdrant_client import models
from typing import Tuple, Generator
from shared_service.qdrant_connector import QdrantConnector, QdrantDataType
from typing import Dict, Any

logger = logging.getLogger(__name__)

class CourseMaterialsExtractor:
    def __init__(self):
        self._data_context = QdrantConnector()

    def extract_course_materials(self, course_name: str, page_size: int = 5) -> Generator[Tuple[Dict[str, Any], Dict[str, Any]], None, None]:
        """
        Extract the course materials for the given course name.
        The course materials are extracted from the Qdrant database.
        """
        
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

        if not overview_record or len(overview_record) == 0:
            raise ValueError("No overview file found for the course")
        
        course_overview = overview_record[0]
        scroll_id=None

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
                limit=page_size,
                offset=scroll_id
            )

            for document in documents:
                yield (course_overview.payload, document.payload)

            if not scroll_id:
                break