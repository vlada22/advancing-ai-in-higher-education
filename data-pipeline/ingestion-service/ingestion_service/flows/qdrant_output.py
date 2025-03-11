from bytewax.outputs import DynamicSink, StatelessSinkPartition
import logging
from typing import List
from shared_service.qdrant_connector import QdrantConnector
from shared_service.config import shared_settings as settings
from langchain_qdrant import FastEmbedSparse, RetrievalMode
from qdrant_client.http.exceptions import UnexpectedResponse
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client.models import Batch

logger = logging.getLogger(__name__)

class QdrantOutput(DynamicSink):
    """ QdrantOutput is a sink that writes data to Qdrant. """

    def __init__(self, client: QdrantConnector, type: str):
        self._client = client
        self._type = type

        self.raw_data_cn = "raw_data"
        self.vector_data_cn = "vector_data"

        # Check if type is valid
        if self._type not in [self.raw_data_cn, self.vector_data_cn]:
            raise ValueError(f"Invalid type {self._type}")

        # Create collections if they don't exist
        self.__create_collection_if_not_exists(self.raw_data_cn, self.raw_data_cn)
        self.__create_collection_if_not_exists(self.vector_data_cn, self.vector_data_cn)

    def build(
        self, step_id: str, worker_index: int, worker_count: int
    ) -> StatelessSinkPartition:
        if(self._type == self.raw_data_cn):
            return QdrantRawOutputPartition(self._client, self.raw_data_cn)
        elif(self._type == self.vector_data_cn):
            return QdrantVectorOutputPartition(self._client, self.vector_data_cn)
        else:
            raise ValueError(f"Unknown type {self._type}")
        
    def __create_collection_if_not_exists(self, collection_name: str, collection_type: str) -> None:
        try:
            self._client.get_collection(collection_name)
        except UnexpectedResponse:
            logger.info(f"Collection {collection_name} not found, creating new {collection_type} collection")
            if collection_type == self.raw_data_cn:
                self._client.create_raw_collection(collection_name)
            elif collection_type == self.vector_data_cn:
                self._client.create_vector_collection(collection_name)
            else:
                raise ValueError(f"Unknown collection type {collection_type}")

class QdrantRawOutputPartition(StatelessSinkPartition):
    """ QdrantRawOutputPartition is a sink partition that writes raw data to Qdrant. """

    def __init__(self, client: QdrantConnector, collection_name: str):
        self._client = client
        self._collection_name = collection_name

    def write_batch(self, items: List[Document]) -> None:
        try:
            batch = self.__prepare_document(items)

            self._client.get_client().upsert(
                collection_name=self._collection_name,
                points=batch
            )

            logger.info(f"Writing {len(items)} items to Qdrant collection {self._collection_name}")
        except Exception:
            logger.exception(f"Error while writing to Qdrant to {self._collection_name}")

            raise
    
    def __prepare_document(self, items: List[Document]) -> Batch:
        ids = [item.metadata["id"] for item in items]
        payloads = [{
            "page_content": item.page_content,
            "metadata": item.metadata
        } for item in items]
        
        return Batch(
            ids=ids,
            payloads=payloads,
            vectors={}
        )


class QdrantVectorOutputPartition(StatelessSinkPartition):
    """ QdrantVectorOutputPartition is a sink partition that writes vector data to Qdrant. """
    def __init__(self, client: QdrantConnector, collection_name: str):
        self._client = client
        self._collection_name = collection_name
        embeddings = HuggingFaceEmbeddings(model_name=settings.vector_embedding_model, model_kwargs={"trust_remote_code": True})
        sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")
        self.__vector_store = QdrantVectorStore(
            client=self._client.get_client(),
            collection_name=collection_name,
            embedding=embeddings,
            sparse_embedding=sparse_embeddings,
            sparse_vector_name="vector_data_sparse",
            retrieval_mode=RetrievalMode.HYBRID
        )

    def write_batch(self, items: List[Document]) -> None:
        try:
            # self.__vector_store.add_documents(documents=items, 
            #                                   ids=[item.metadata["id"] for item in items])
            logger.info(f"Writing {len(items)} items to Qdrant collection {self._collection_name}")
            for item in items:
                self.__vector_store.add_documents(documents=[item], 
                                                  ids=[item.metadata["id"]])
        except Exception:
            logger.exception(f"Error while writing to Qdrant to {self._collection_name}")

            raise