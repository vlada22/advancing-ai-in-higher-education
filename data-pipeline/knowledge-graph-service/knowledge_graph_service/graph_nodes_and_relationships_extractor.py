from collections import defaultdict
from itertools import combinations
from sentence_transformers import SentenceTransformer, util
import numpy as np
import uuid
import logging
from langchain.prompts import (
ChatPromptTemplate,
HumanMessagePromptTemplate,
SystemMessagePromptTemplate
)
from shared_service.llm_provider import LLMType, LLMProvider
from typing import Dict, Tuple, List, Set
from langchain_core.messages import AIMessage
from sentence_transformers import SentenceTransformer, util
from knowledge_graph_service.helpers import Helpers
import uuid
from langchain_community.graphs.graph_document import GraphDocument, Node, Relationship
from langchain_core.documents import Document
import torch

logger = logging.getLogger(__name__)

class GraphNodesAndRelationshipsExtractor:
    def __init__(self, course_name: str, tokenizer_model:str, llm_model: str, llm_type: LLMType, model_name: str, thresholds: dict, inter_thresholds: dict, jaccard_threshold: float, use_llm: bool):
        self.thresholds = thresholds
        self.inter_thresholds = inter_thresholds
        self.jaccard_threshold = jaccard_threshold
        self.use_llm = use_llm
        self.model = SentenceTransformer(model_name, trust_remote_code=True, tokenizer_kwargs={"clean_up_tokenization_spaces": True})
        self.nodes_by_type = defaultdict(list)
        self.nodes_by_chunk = defaultdict(list)
        self.course_name = course_name
        self._llm = LLMProvider(
            tokenizer_model=tokenizer_model,
            llm_model=llm_model,
            llm_type=llm_type
        )

        self._graph_nodes: List[Node] = []
        self._graph_relationships: List[Relationship] = []
        self.__node_lookup: Dict[str, Node] = {}

    def load_nodes(self, folder_path: str):
        self.nodes_by_type = Helpers.load_nodes_from_files(self.course_name, folder_path)
        # nodes by chunk
        for _, nodes in self.nodes_by_type.items():
            for node in nodes:
                chunk = node['file']
                self.nodes_by_chunk[chunk].append(node)

    def extract_relationships(self, folder_path: str) -> GraphDocument:
        self.load_nodes(folder_path=folder_path)
        print(f"Loaded {len(self.nodes_by_chunk)} chunks with {len(self._graph_nodes)} nodes and {len(self._graph_relationships)} relationships.")
        
        self.__create_grounding_nodes_and_relationships()
        print(f"Created grounding nodes and relationships with {len(self._graph_nodes)} nodes and {len(self._graph_relationships)} relationships.")

        self.__create_chunk_nodes_and_intra_relationships()
        print(f"Created intra-chunk relationships with {len(self._graph_nodes)} nodes and {len(self._graph_relationships)} relationships.")

        self.__create_inter_chunk_relationships()
        print(f"Created inter-chunk relationships with {len(self._graph_nodes)} nodes and {len(self._graph_relationships)} relationships.")

        return GraphDocument(
            nodes=self._graph_nodes,
            relationships=self._graph_relationships,
            source=Document(page_content="")
        )
    
    def __create_inter_chunk_relationships(self):
        if self.use_llm:
            self.__create_inter_chunk_relationships_with_llm()
        else:
            self.__create_inter_chunk_relationships_no_llm()
    
    def __create_inter_chunk_relationships_no_llm(self):
        chunk_pairs = combinations(self.nodes_by_chunk.keys(), 2)
        for chunk_a, chunk_b in chunk_pairs:
            nodes_a = self.nodes_by_chunk[chunk_a]
            nodes_b = self.nodes_by_chunk[chunk_b]

            text_sim_matrix, keyword_sim_matrix, prerequisite_sim_matrix = self.__compute_inter_chunk_similarity_matrices(nodes_a, nodes_b)

            self.__add_relationships(nodes_a, nodes_b, text_sim_matrix, keyword_sim_matrix, prerequisite_sim_matrix, self.thresholds)

    def __create_inter_chunk_relationships_with_llm(self):
        chunk_pairs = combinations(self.nodes_by_chunk.keys(), 2)
        batched_prompts: List[Tuple[Tuple[ChatPromptTemplate, int], int]] = []
        for chunk_a, chunk_b in chunk_pairs:
            nodes_a = self.nodes_by_chunk[chunk_a]
            nodes_b = self.nodes_by_chunk[chunk_b]

            candidate_pairs = self.__pre_screen_inter_chunk_nodes(nodes_a, nodes_b)

            batch = self.__batch_prompt_generation(candidate_pairs, context_window=self._llm.get_model_context_window_size())
            batched_prompts.extend(batch)

        for (prompt, token_size), batch_size in batched_prompts:
            chain = (prompt | self._llm.get_llm())
            response: AIMessage = chain.invoke({
                "course_name": self.course_name
            })

            res = LLMProvider.extract_json_from_response(response.content)
            relationships = res["relationships"]
            for relationship in relationships:
                source_id = relationship["source"]
                target_id = relationship["target"]
                rtype = relationship["type"]
                if rtype not in ["HAS_PREREQUISITE", "USES", "APPLIES_TO", "IS_RELATED_TO"]:
                    raise ValueError(f"Invalid relationship type: {rtype}")
                source = self.__node_lookup[source_id]
                target = self.__node_lookup[target_id]
                self._graph_relationships.append(
                    Relationship(
                        type=rtype,
                        source=source,
                        target=target,
                        properties={"score": relationship["score"]}
                    )
                )
            
            logger.info(f"{batch_size}/{token_size}/{len(relationships)} = Processed batch of {batch_size} with {token_size} tokens and generated {len(relationships)} inter-chunk relationships.")

    def __batch_prompt_generation(self, nodes: List[Tuple[dict, dict]], context_window: int) -> List[Tuple[Tuple[ChatPromptTemplate, int], int]]:
        """
        Generate chat prompts for a batch of node pairs while respecting the context window size.
        """
        batches = []
        current_batch = []
        current_tokens = 0

        for node_pair in nodes:
            # Calculate tokens for just the new pair
            _, new_pair_tokens = self.__generate_prompt_with_token_count([node_pair])

            # Check if adding the new pair exceeds the context window
            if current_tokens + new_pair_tokens > context_window:
                # Finalize the current batch
                batches.append(current_batch)
                current_batch = [node_pair]  # Start a new batch with the current pair
                current_tokens = new_pair_tokens
            else:
                # Add the new pair to the current batch
                current_batch.append(node_pair)
                current_tokens += new_pair_tokens

        # Add the final batch if not empty
        if current_batch:
            batches.append(current_batch)

        # Generate prompts for each batch
        return [(self.__generate_prompt_with_token_count(batch), len(batch)) for batch in batches]


    def __pre_screen_inter_chunk_nodes(self, nodes_a: List[dict], nodes_b: List[dict]) -> List[Tuple[dict, dict]]:
        # Compute inter-chunk similarity matrices
        text_sim_matrix, keyword_sim_matrix, prerequisite_sim_matrix = self.__compute_inter_chunk_similarity_matrices(nodes_a, nodes_b)

        candidates = []
        for i, node_a in enumerate(nodes_a):
            for j, node_b in enumerate(nodes_b):
                # Retrieve similarity scores
                text_sim = text_sim_matrix[i, j]
                keyword_sim = keyword_sim_matrix[i, j]
                prerequisite_sim = prerequisite_sim_matrix[i, j]

                # Add to candidates if any criterion meets its threshold
                if (text_sim > self.inter_thresholds["text"] or
                    keyword_sim > self.inter_thresholds["keywords"] or
                    prerequisite_sim > self.inter_thresholds["prerequisite"]):
                    candidates.append((node_a, node_b))

        return candidates
        
    def __create_chunk_nodes_and_intra_relationships(self):
        for chunk, nodes in self.nodes_by_chunk.items():
            # Create nodes and relationships for each node in the chunk
            self.__create_nodes_and_grounding_relationships(chunk, nodes)

            # Create similarity matrices for the chunk
            text_sim_matrix, keyword_sim_matrix, prerequisite_sim_matrix = self.__compute_intra_chunk_similarity_matrices(nodes)
            
            # Add intra-chunk relationships
            self.__add_relationships(nodes, nodes, text_sim_matrix, keyword_sim_matrix, prerequisite_sim_matrix, self.thresholds)

    def __add_relationships(self, nodes_a: List[dict], nodes_b: List[dict], text_sim_matrix: torch.Tensor, keyword_sim_matrix: torch.Tensor, prerequisite_sim_matrix: torch.Tensor, thresholds: dict):
        same_nodes = nodes_a == nodes_b
        seen_relationships = set()
        for i, node_a in enumerate(nodes_a):
            for j, node_b in enumerate(nodes_b):
                # Skip self-relationships if required
                if i == j and same_nodes:
                    continue

                relationship_key = (node_a["id"], node_b["id"])
                reverse_key = (node_b["id"], node_a["id"])

                # Skip duplicate relationships, but allow reverse relationships
                if relationship_key in seen_relationships:
                    continue
                seen_relationships.add(relationship_key)

                if text_sim_matrix[i, j] > thresholds['text']:
                    relationship_type = "USES" if node_a["type"] == "tools" and node_b["type"] == "topics" else "APPLIES_TO"
                    self._graph_relationships.append(
                        Relationship(
                            type=relationship_type,
                            source=self.__node_lookup[node_a["id"]],
                            target=self.__node_lookup[node_b["id"]],
                            properties={"score": text_sim_matrix[i, j].item()}
                        )
                    )

                if keyword_sim_matrix[i, j] > thresholds['keywords']:
                    self._graph_relationships.append(
                        Relationship(
                            type="IS_RELATED_TO",
                            source=self.__node_lookup[node_a["id"]],
                            target=self.__node_lookup[node_b["id"]],
                            properties={"score": keyword_sim_matrix[i, j].item()}
                        )
                    )

                if prerequisite_sim_matrix[i, j] > thresholds['prerequisite']:
                    # skip reverse relationships
                    if reverse_key in seen_relationships:
                        continue
                    seen_relationships.add(reverse_key)

                    self._graph_relationships.append(
                        Relationship(
                            type="HAS_PREREQUISITE",
                            source=self.__node_lookup[node_a["id"]],
                            target=self.__node_lookup[node_b["id"]],
                            properties={"score": prerequisite_sim_matrix[i, j].item()}
                        )
                    )

    def __create_nodes_and_grounding_relationships(self, chunk: str, nodes: List[dict]):
        for node in nodes:
                graph_node = Node(
                    id=node["id"],
                    type=node["type"],
                    properties={
                        "name": node["name"],
                        "text": node["text"],
                        "keywords": node["keywords"],
                        "difficulty": node["difficulty"],
                        "prerequisites": node["prerequisites"],
                    }
                )

                self._graph_nodes.append(graph_node)
                self.__node_lookup[graph_node.id] = graph_node

                self._graph_relationships.append(
                    Relationship(
                        type="IS_PART_OF",
                        source=self.__node_lookup[chunk],
                        target=graph_node,
                        properties={}
                    )
                )

    def __compute_inter_chunk_similarity_matrices(self, nodes_a: List[dict], nodes_b: List[dict]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Assume that embeddings have already been computed for each node, as they are required for similarity calculations
        num_nodes_a = len(nodes_a)
        num_nodes_b = len(nodes_b)

        text_embeddings_a = torch.stack([node["text_embedding"] for node in nodes_a])
        text_embeddings_b = torch.stack([node["text_embedding"] for node in nodes_b])

        keywords_embeddings_a = torch.stack([node["keywords_embedding"] for node in nodes_a])
        keywords_embeddings_b = torch.stack([node["keywords_embedding"] for node in nodes_b])

        prerequisites_embeddings_a = torch.stack([node["prerequisites_embedding"] for node in nodes_a])
        name_embeddings_b = torch.stack([node["name_embedding"] for node in nodes_b])

        text_sim_matrix = util.cos_sim(text_embeddings_a, text_embeddings_b)
        keywords_sem_sim_matrix = util.cos_sim(keywords_embeddings_a, keywords_embeddings_b)

        device = keywords_sem_sim_matrix.device
        jaccard_sim_matrix = torch.zeros((num_nodes_a, num_nodes_b), device=device)
        for i in range(num_nodes_a):
            for j in range(num_nodes_b):
                jaccard_sim_matrix[i, j] = Helpers.calculate_jaccard_similarity(nodes_a[i]["keywords"], nodes_b[j]["keywords"])
        keywords_sim_matrix = (1 - self.jaccard_threshold) * keywords_sem_sim_matrix + self.jaccard_threshold * jaccard_sim_matrix

        prerequisite_sim_matrix = util.cos_sim(prerequisites_embeddings_a, name_embeddings_b)

        return text_sim_matrix, keywords_sim_matrix, prerequisite_sim_matrix

    def __compute_intra_chunk_similarity_matrices(self, nodes: List[dict]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            required_columns = ["text", "keywords", "prerequisites", "name"]
            for column in required_columns:
                Helpers.compute_embeddings_batch(self.model, column, nodes)
            
            for column in required_columns:
                for idx, node in enumerate(nodes):
                    if f"{column}_embedding" not in node or node[f"{column}_embedding"] is None:
                        raise ValueError(f"Node {idx} is missing {column}_embedding")

            num_nodes = len(nodes)

            text_embeddings = torch.stack([node["text_embedding"] for node in nodes])
            text_sim_matrix = util.cos_sim(text_embeddings, text_embeddings)

            keywords_embeddings = torch.stack([node["keywords_embedding"] for node in nodes])
            keywords_sem_sim_matrix = util.cos_sim(keywords_embeddings, keywords_embeddings)
            device = keywords_sem_sim_matrix.device
            jaccard_sim_matrix = torch.zeros((num_nodes, num_nodes), device=device)
            for i in range(num_nodes):
                for j in range(num_nodes):
                    jaccard_sim_matrix[i, j] = Helpers.calculate_jaccard_similarity(nodes[i]["keywords"], nodes[j]["keywords"])
            keywords_sim_matrix = (1 - self.jaccard_threshold) * keywords_sem_sim_matrix + self.jaccard_threshold * jaccard_sim_matrix

            prerequisites_embeddings = torch.stack([node["prerequisites_embedding"] for node in nodes])
            name_embeddings = torch.stack([node["name_embedding"] for node in nodes])
            prerequisite_sim_matrix = util.cos_sim(prerequisites_embeddings, name_embeddings)

            return text_sim_matrix, keywords_sim_matrix, prerequisite_sim_matrix

    def __create_grounding_nodes_and_relationships(self):
        document_names: Set[str] = set()
        chunk_names: Set[str] = set()
        for _, nodes in self.nodes_by_type.items():
            for node in nodes:
                chunk = node['file']
                doc = chunk.rsplit("_", 1)[0]
                document_names.add(doc)
                chunk_names.add(chunk)

        course_node = Node(
            id=f"course_{uuid.uuid4()}",
            type="Course",
            properties={
                'name': self.course_name,
            }
        )
        self._graph_nodes.append(course_node)
        self.__node_lookup[course_node.id] = course_node

        for doc in document_names:
            doc_node = Node(
                id=f"document_{uuid.uuid4()}",
                type="Document",
                properties={
                    'name': doc,
                    'type': 'md'
                }
            )
            self._graph_nodes.append(doc_node)
            self.__node_lookup[doc_node.id] = doc_node

            self._graph_relationships.append(
                Relationship(
                    type="IS_PART_OF",
                    source=course_node,
                    target=doc_node,
                    properties={}
                )
            )

            for chunk in chunk_names:
                if not chunk.startswith(doc):
                    continue

                chunk_node = Node(
                    id=chunk,
                    type="Chunk",
                    properties={
                        'name': chunk,
                    }
                )
                self._graph_nodes.append(chunk_node)
                self.__node_lookup[chunk_node.id] = chunk_node

                self._graph_relationships.append(
                    Relationship(
                        type="IS_PART_OF",
                        source=doc_node,
                        target=chunk_node,
                        properties={}
                    )
                )

    def __generate_prompt_with_token_count(self, nodes: List[Tuple[dict, dict]]) -> Tuple[ChatPromptTemplate, int]:
        """
        Generate a prompt for the knowledge graph extraction.
        """

        system_text = """
        You are a knowledge graph assistant tasked with extracting and scoring relationships between nodes derived from course materials. 
        Your job is to determine the most appropriate relationship type for each node pair based on provided node details and criteria.
        Always return a JSON structure summarizing the relationships, their types, and confidence scores.
        Ensure the relationships are consistent, concise, and meaningful for the knowledge graph.
        """

        human_text = """
        Identify relationships between the following pairs of nodes for the course: **{course_name}**.

        **Important Rules:**
        - Avoid cyclic relationships in the graph:
            - If both `a -> b` and `b -> a` are valid relationships, choose only the most significant one and omit the other.
            - Ensure the graph structure remains acyclic to avoid redundancy and confusion.
    
        **Available Relationship Types:**
        - `HAS_PREREQUISITE`: Indicates that one node is a prerequisite for another.
          Example: Concept: "Neural Networks" -> HAS_PREREQUISITE -> Topic: "Linear Algebra"

        - `USES`: Connects methods/tools to concepts they use.
          Example: Tool: "TensorFlow" -> USES -> Concept: "Neural Networks"

        - `APPLIES_TO`: Links methods/tools to topics they apply to.
          Example: Method: "Gradient Descent" -> APPLIES_TO -> Topic: "Optimization"

        - `IS_RELATED_TO`: A general-purpose relationship for loosely connected nodes.
          Example: Concept: "Probability" -> IS_RELATED_TO -> Concept: "Statistics"

        **Scoring Criteria for Confidence (`score`):**
        - **text Similarity**: Similarity between the text of the nodes.
        - **Keyword Similarity**: Overlap or relatedness of node keywords.
        - **Prerequisite Match**: Alignment between node prerequisites.
        - **Relevance to Context**: Appropriateness of the relationship for educational contexts.

        **Response Format**:
        ```json
        {{
            "relationships": [
                {{
                    "source": "node1_id",
                    "target": "node2_id",
                    "type": "relationship_type",
                    "score": float  // Confidence score between 0.0 and 1.0
                }},
                ...
            ]
        }}
        ```

        **Important Notes:**
        - Provide **only one relationship type** per pair.
        - Include a confidence score (`score`) between `0.0` and `1.0` for each relationship, reflecting how strongly the type fits the pair.
        - If no suitable relationship applies, exclude the pair from the JSON response.

        **Node Pairs for Analysis**:
        """

        # Add details for each pair of nodes
        for idx, (node1, node2) in enumerate(nodes):
            human_text += f"""
        Pair {idx + 1}:
        - **Node 1**:
            - ID: {node1['id']}
            - Name: {node1['name']}
            - text: {node1['text']}
            - Keywords: {', '.join(node1['keywords'])}
            - Difficulty: {node1.get('difficulty', 'unknown')}
            - Prerequisites: {', '.join(node1.get('prerequisites', []))}
            - Type: {node1['type']}
        - **Node 2**:
            - ID: {node2['id']}
            - Name: {node2['name']}
            - text: {node2['text']}
            - Keywords: {', '.join(node2['keywords'])}
            - Difficulty: {node2.get('difficulty', 'unknown')}
            - Prerequisites: {', '.join(node2.get('prerequisites', []))}
            - Type: {node2['type']}
        """
            
        system_tokens = self._llm.count_tokens(system_text)
        human_tokens = self._llm.count_tokens(human_text)

        return ChatPromptTemplate.from_messages(
            [
                SystemMessagePromptTemplate.from_template(system_text), 
                HumanMessagePromptTemplate.from_template(human_text)
            ]
        ), system_tokens + human_tokens


