import logging
import os
import json
from knowledge_graph_service.course_materials_extractor import CourseMaterialsExtractor
from knowledge_graph_service.node_extractor import NodeExtractor
from knowledge_graph_service.node_deduplicator import NodeDeduplicator
from knowledge_graph_service.graph_nodes_and_relationships_extractor import GraphNodesAndRelationshipsExtractor
from shared_service.llm_provider import LLMType
from langchain_neo4j import Neo4jGraph
from knowledge_graph_service.config import graph_settings
from langchain_community.graphs.graph_document import GraphDocument
from langchain_huggingface import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)

class KnowledgeGraphBulder:
    def __init__(self, tokenizer_model:str, llm_model: str, llm_type: LLMType, embedding_model_name: str):
        self._tokenizer_model = tokenizer_model
        self._llm_model = llm_model
        self._llm_type = llm_type
        self._embedding_model_name = embedding_model_name
        self._graph = Neo4jGraph(
            url=graph_settings.neo4j_url,
            username=graph_settings.neo4j_user,
            password=graph_settings.neo4j_password,
            enhanced_schema=True
        )
        self._course_extractor = CourseMaterialsExtractor()
        self._node_extractor = NodeExtractor(
            tokenizer_model=tokenizer_model,
            llm_model=llm_model,
            llm_type=llm_type
        )

    def store_graph_to_neo4j_with_embeddings(self, course: str, base_path: str, graph_path: str = "knowledge_graph"):
        """
        Store the knowledge graph to the Neo4j database with embeddings.
        """
        path = os.path.join(base_path, graph_path, f"{course}_graph.json")
        
        if not os.path.exists(path):
            raise ValueError(f"Graph file not found for {course}")
        
        with open(path, "r", encoding="utf-8") as f:
            json_data = json.load(f)
        
        graph_document = GraphDocument.model_validate(json_data)
        
        embeddings = HuggingFaceEmbeddings(model_name=self._embedding_model_name, model_kwargs={"trust_remote_code": True})
        embedding_size = 0
        nodes_to_embed = [node for node in graph_document.nodes if node.type in ["topics", "concepts", "methods", "tools"]]
        text_embeddings = embeddings.embed_documents([node.properties["text"] for node in nodes_to_embed])
        for idx, node in enumerate(nodes_to_embed):
            if embedding_size == 0:
                embedding_size = len(text_embeddings[idx])

            node.properties["text_embedding"] = text_embeddings[idx]
            node.properties["type"] = node.type
            node.type = "CEntity"

            # change this node in the relationships as well
            for relationship in graph_document.relationships:
                if relationship.source.id == node.id:
                    relationship.source = node
                if relationship.target.id == node.id:
                    relationship.target = node
        
        if embedding_size == 0:
            raise ValueError("No embeddings found for the nodes")

        self._graph.add_graph_documents([graph_document])

        create_vector_index = f"""
CREATE VECTOR INDEX vector_index_centity IF NOT EXISTS
FOR (n:CEntity)
ON (n.text_embedding)
OPTIONS {{
  indexConfig: {{
    `vector.dimensions`: {embedding_size},
    `vector.similarity_function`: 'cosine'
  }}
}}
"""
        create_fulltext_index = f"""
CREATE FULLTEXT INDEX keyword IF NOT EXISTS
FOR (n:CEntity) ON EACH [n.text]
        """

        self._graph.query(create_vector_index)
        self._graph.query(create_fulltext_index)

        logger.info(f"store_graph_to_neo4j_with_embeddings = Stored graph for {course} to Neo4j with embeddings {len(graph_document.nodes)} nodes and {len(graph_document.relationships)} relationships")

    def store_graph_to_neo4j(self, course: str, base_path: str, graph_path: str = "knowledge_graph"):
        """
        Store the knowledge graph to the Neo4j database.
        """
        path = os.path.join(base_path, graph_path, f"{course}_graph.json")
        
        if not os.path.exists(path):
            raise ValueError(f"Graph file not found for {course}")
        
        with open(path, "r", encoding="utf-8") as f:
            json_data = json.load(f)
        
        graph_document = GraphDocument.model_validate(json_data)
        self._graph.add_graph_documents([graph_document])
        logger.info(f"store_graph_to_neo4j = Stored graph for {course} to Neo4j {len(graph_document.nodes)} nodes and {len(graph_document.relationships)} relationships")

    def generate_knowledge_graph(self, course: str, 
                                 base_path: str,
                                 thresholds: dict = {'text': 0.75, 'keywords': 0.75, 'prerequisite': 0.75},
                                 inter_thresholds: dict = {'text': 0.75, 'keywords': 0.75, 'prerequisite': 0.75},
                                 jaccard_threshold: float = 0.4, 
                                 use_llm: bool = False,
                                 possible_output_path: str = "possible", 
                                 deduplicated_output_path: str = "deduplicated", 
                                 deduplicated_llm_output_path: str = "deduplicated_only", 
                                 graph_output_path: str = "knowledge_graph"):
        """
        Generate the knowledge graph for the given course.
        """
        self.extract_nodes_from_materials(course=course, base_path=base_path, possible_output_path=possible_output_path, deduplicated_output_path=deduplicated_output_path, deduplicated_llm_output_path=deduplicated_llm_output_path)
        self.extract_graph_nodes_and_relationships(course=course, 
                                                   base_path=base_path, 
                                                   thresholds=thresholds,
                                                   inter_thresholds=inter_thresholds,
                                                   jaccard_threshold=jaccard_threshold,
                                                   use_llm=use_llm,
                                                   deduplicated_path=deduplicated_output_path, 
                                                   output_path=graph_output_path)

    def extract_graph_nodes_and_relationships(self, 
                                              course: str, 
                                              base_path: str,
                                              thresholds: dict,
                                              inter_thresholds: dict,
                                              jaccard_threshold: float, 
                                              use_llm: bool,
                                              deduplicated_path: str = "possible", output_path: str = "knowledge_graph"):
        deduplicated_path = os.path.join(base_path, deduplicated_path)
        output_path = os.path.join(base_path, output_path)

        if os.path.exists(f"{output_path}/{course}_graph.json"):
            logger.info(f"extract_graph_nodes_and_relationships = Skipping {course}_graph.json as it already exists")
            return
        
        extractor = GraphNodesAndRelationshipsExtractor(
            course_name=course,
            tokenizer_model=self._tokenizer_model,
            llm_model=self._llm_model,
            llm_type=self._llm_type,
            model_name=self._embedding_model_name,
            thresholds=thresholds,
            inter_thresholds=inter_thresholds,
            jaccard_threshold=jaccard_threshold,
            use_llm=use_llm
        )

        doc = extractor.extract_relationships(folder_path=deduplicated_path)

        with open(f"{output_path}/{course}_graph.json", "w", encoding="utf-8") as f:
            f.write(doc.model_dump_json(indent=4))

        logger.info(f"extract_graph_nodes_and_relationships = Extracted graph with {len(doc.nodes)} nodes and {len(doc.relationships)} relationships for {course} to {output_path}/{course}_graph.json")

    def extract_nodes_from_materials(self, course: str, base_path: str, possible_output_path: str = "possible", deduplicated_output_path: str = "deduplicated", deduplicated_llm_output_path: str = "deduplicated_only"):
        possible_output_path = os.path.join(base_path, possible_output_path)
        deduplicated_output_path = os.path.join(base_path, deduplicated_output_path)
        deduplicated_llm_output_path = os.path.join(base_path, deduplicated_llm_output_path)
        
        self.extract_possible_nodes_from_materials(course=course, output_path=possible_output_path)
        self.deduplicate_nodes_from_materials(course=course, folder_path=possible_output_path, output_path=deduplicated_output_path, deduplicated_llm_output_path=deduplicated_llm_output_path)

    def deduplicate_nodes_from_materials(self, course: str, folder_path: str, output_path: str, deduplicated_llm_output_path: str = None):
        if os.path.exists(f"{output_path}/{course}_deduplicated.json"):
            logger.info(f"deduplicate_nodes_from_materials = Skipping {course}_deduplicated.json as it already exists")
            return
        
        node_deduplicator = NodeDeduplicator(
            course_name=course,
            tokenizer_model=self._tokenizer_model,
            llm_model=self._llm_model,
            llm_type=self._llm_type,
            model_name=self._embedding_model_name
        )

        nodes, deduplicate_nodes = node_deduplicator.deduplicate_nodes(folder_path=folder_path)

        if deduplicated_llm_output_path:
            with open(f"{deduplicated_llm_output_path}/{course}_deduplicated.json", "w", encoding="utf-8") as f:
                json.dump(deduplicate_nodes, f, indent=4, ensure_ascii=False)
            logger.info(f"deduplicate_nodes_from_materials = Extracted total {len(deduplicate_nodes)} deduplicated nodes for {course} to {deduplicated_llm_output_path}/{course}_deduplicated.json")

        with open(f"{output_path}/{course}_deduplicated.json", "w", encoding="utf-8") as f:
            json.dump(nodes, f, indent=4, ensure_ascii=False)
        logger.info(f"deduplicate_nodes_from_materials = Extracted total {len(nodes)} nodes for {course} to {output_path}/{course}_deduplicated.json")

    def extract_possible_nodes_from_materials(self, course: str, output_path: str):
        count = 0
        for overview, document in self._course_extractor.extract_course_materials(course_name=course):
            course_overview = overview["page_content"]
            document_text = document["page_content"]
            document_name = document["metadata"]["id"]

            if(os.path.exists(f"{output_path}/{course}_{document_name}_0.json")):
                logger.info(f"extract_possible_nodes_from_materials = Skipping {course}_{document_name}.json as it already exists")
                continue

            for inx, node in enumerate(self._node_extractor.extract_possible_nodes(
                    course_name=course,
                    course_overview=course_overview,
                    text=document_text
                )):
                    node["metadata"] = document["metadata"] 

                    with open(f"{output_path}/{course}_{document_name}_{inx}.json", "w", encoding="utf-8") as f:
                        json.dump(node, f, indent=4, ensure_ascii=False)
                    count += 1

        logger.info(f"extract_possible_nodes_from_materials = Extracted {count} nodes for {course}")