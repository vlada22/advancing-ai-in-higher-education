import bytewax.operators as op
from bytewax.dataflow import Dataflow
from ingestion_service.models.flow_handlers import (
    PdfMessageHandler,
    RawDataHandler,
    ChunkingHandler
)
from ingestion_service.flows.rabbitmq_input import RabbitMQSource
from ingestion_service.flows.qdrant_output import QdrantOutput
import logging
from shared_service.qdrant_connector import QdrantConnector
from shared_service.file_type_map import FileTypeMap

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()]
)

logger = logging.getLogger(__name__)

logger.info("Creating Dataflow instance")

file_type = FileTypeMap()
connector = QdrantConnector()

# Create a new Dataflow instance
flow = Dataflow("ingestion_service")

# Create a list of input sources
inputs = [
    op.input(f"pdf_input_{item}", flow, RabbitMQSource(queue_name=item)) for item in file_type.get_types()
]
step = op.merge("merge_inputs", *inputs)
#step = op.input("pdf_input", flow, RabbitMQSource(queue_name="pdf"))
clean_step = op.map("clean_message", step, PdfMessageHandler.handle_message)
step = op.map("convert_document", clean_step, RawDataHandler.handle_message)
op.output("output_to_non_vector_collection", step, QdrantOutput(client=connector, type="raw_data"))
step = op.flat_map("chunk_document", clean_step, ChunkingHandler.handle_message)
op.output("output_to_vector_collection", step, QdrantOutput(client=connector, type="vector_data"))
