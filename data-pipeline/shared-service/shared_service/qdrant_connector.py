from qdrant_client import QdrantClient, models
from qdrant_client.conversions import common_types as types
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.http.models import Batch, Distance, VectorParams
import logging
from enum import Flag, auto
from typing import List, Tuple, Optional
from shared_service.config import shared_settings as settings

logger = logging.getLogger(__name__)

class QdrantDataType(Flag):
    PAYLOAD = auto()
    VECTOR = auto()
    BOTH = PAYLOAD | VECTOR

class QdrantConnector:
    _instance: QdrantClient | None = None

    def __init__(self) -> None:
        if self._instance is None:
            logger.info(f"Connecting to Qdrant database on {settings.qdrant_use_local} with host={settings.qdrant_database_host}, port={settings.qdrant_database_port}, url={settings.qdrant_cloud_url}")
            try:
                if settings.qdrant_use_local:
                    self._instance = QdrantClient(
                        host = settings.qdrant_database_host,
                        port = settings.qdrant_database_port
                    )
                else:
                    self._instance = QdrantClient(
                        url=settings.qdrant_cloud_url,
                        api_key=settings.qdrant_api_key,
                    )
            except Exception:
                logger.exception(
                    f"An error occurred while connecting to the database with host={settings.qdrant_database_host}, port={settings.qdrant_database_port}, url={settings.qdrant_cloud_url}"
                )
                raise

    def create_raw_collection(self, collection_name: str):
        self._instance.create_collection(
            collection_name=collection_name, vectors_config={}
        )

    def create_vector_collection(self, collection_name: str):
        self._instance.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=settings.vector_embedding_size, distance=Distance.COSINE
            ),
            sparse_vectors_config={
                "vector_data_sparse": models.SparseVectorParams(
                    index=models.SparseIndexParams()
                )
            }
        )

    def scroll_collection(
            self, 
            data_type: QdrantDataType,
            collection_name: str,
            filter: models.Filter,
            offset: str = None,
            limit: int = 100) -> Tuple[List[types.Record], Optional[types.PointId]]:
        return self._instance.scroll(
            collection_name=collection_name,
            scroll_filter=filter,
            offset=offset,
            limit=limit,
            with_payload=data_type in (QdrantDataType.PAYLOAD, QdrantDataType.BOTH),
            with_vectors=data_type in (QdrantDataType.VECTOR, QdrantDataType.BOTH)
        )
    
    def get_collection(self, collection_name: str):
        return self._instance.get_collection(collection_name)

    def get_client(self) -> QdrantClient:
        return self._instance

    def close(self):
        if self._instance:
            self._instance.close()
            logger.info("Qdrant connection closed.")