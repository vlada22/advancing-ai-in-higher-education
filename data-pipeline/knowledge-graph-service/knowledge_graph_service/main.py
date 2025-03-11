import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()]
)

from knowledge_graph_service.graph_generator import GraphGenerator
from shared_service.llm_provider import LLMType
from knowledge_graph_service.graph_builder import KnowledgeGraphBulder
from shared_service.llm_provider import LLMType

logger = logging.getLogger(__name__)

def main():
    generate_knowledge_graph_v2()

def generate_knowledge_graph_v2():
    courses = ["operating_systems", "web_design", "data_science", "integrated_systems"]
    courses = ["data_science", "integrated_systems"]

    for course in courses:
        builder = KnowledgeGraphBulder(
            tokenizer_model="gpt-4o",
            llm_model="gpt-4o",
            llm_type=LLMType.OPENAI,
            embedding_model_name="Alibaba-NLP/gte-large-en-v1.5"
        )

        logger.info(f"Generating knowledge graph for course: {course}")
        builder.generate_knowledge_graph(course=course, base_path="./data")
        builder.store_graph_to_neo4j_with_embeddings(course=course, base_path="./data")


def generate_knowledge_graph_v1():

    generator = GraphGenerator(
        tokenizer_model="gpt-4o",
        llm_model="gpt-4o",
        llm_type=LLMType.OPENAI
    )

    courses = ["operating_systems", "web_design", "data_science", "integrated_systems"]

    def _gen(generator: GraphGenerator, courses: list):
        for course in courses:
            graph, stats = generator.generate_graph(course_name=course)
            generator.save_graph(graph)
            
            logger.info(f"Knowledge graph generated for course: {course} with {len(graph.nodes)} nodes and {len(graph.relationships)} relationships")
            logger.info("--------------------------------------------------")

    _gen(generator, courses)