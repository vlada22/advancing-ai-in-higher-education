from collections import defaultdict
from itertools import combinations
from sentence_transformers import SentenceTransformer, util
import logging
from langchain.prompts import (
ChatPromptTemplate,
HumanMessagePromptTemplate,
SystemMessagePromptTemplate
)
from shared_service.llm_provider import LLMType, LLMProvider
from typing import Dict, Tuple, List
from langchain_core.messages import AIMessage
from knowledge_graph_service.helpers import Helpers

logger = logging.getLogger(__name__)

class NodeDeduplicator:
    def __init__(self, course_name: str, tokenizer_model:str, llm_model: str, llm_type: LLMType, model_name: str, thresholds={'jaccard': 0.3, 'embedding': 0.7, 'text': 0.7}):
        self.thresholds = thresholds
        self.model = SentenceTransformer(model_name, trust_remote_code=True, tokenizer_kwargs={"clean_up_tokenization_spaces": True})
        self.nodes_by_type = defaultdict(list)
        self.course_name = course_name
        self._llm = LLMProvider(
            tokenizer_model=tokenizer_model,
            llm_model=llm_model,
            llm_type=llm_type
        )

    def get_possible_duplicated_nodes(self, folder_path: str) -> Dict[str, list]:
        """Deduplicate nodes from JSON files in the specified folder."""
        self.nodes_by_type = Helpers.load_nodes_from_files(self.course_name, folder_path)

        return self.__find_possible_duplicates()
        
    def deduplicate_nodes(self, folder_path: str) -> Tuple[Dict[str, list], List[dict]]:
        """
        Deduplicate nodes from JSON files in the specified folder.
        """
        possible_duplicates = self.get_possible_duplicated_nodes(folder_path=folder_path)

        duplicated_nodes_final = []
        for _, duplicate_pairs in possible_duplicates.items():
            if len(duplicate_pairs) == 0:
                continue

            duplicated_nodes_final.extend(duplicate_pairs)
        
        if len(duplicated_nodes_final) == 0:
            return self.nodes_by_type, []
        print(duplicated_nodes_final)
        prompt = self.__create_llm_prompt_batch(duplicated_nodes_final)
        
        chain = (prompt | self._llm.get_llm())
        response: AIMessage = chain.invoke({
            "course_name": self.course_name
        })

        res = LLMProvider.extract_json_from_response(response.content)
        deduplicated_nodes = res["merged_nodes"]
        self.process_duplicated_nodes(possible_duplicates, deduplicated_nodes)

        return self.nodes_by_type, deduplicated_nodes
    
    def process_duplicated_nodes(self, possible_duplicates: Dict[str, List[Tuple[dict, dict, float]]], duplicated_nodes: List[dict]):
        """Process LLM response to remove duplicates and add merged nodes."""

        ids_to_remove = set()
        nodes_files = dict()

        for merged_node in duplicated_nodes:
            # Extract IDs from the merged node
            merged_ids = set([m.strip() for m in merged_node["id"].split("+")])
            # Search for all pairs in possible_duplicates involving any of these IDs
            for node_type, pairs in possible_duplicates.items():
                for node1, node2, _ in pairs:
                    if node1["id"] in merged_ids or node2["id"] in merged_ids:
                        ids_to_remove.add(node1["id"])
                        ids_to_remove.add(node2["id"])
                        nodes_files[node1["id"]] = node1["file"]
                        nodes_files[node2["id"]] = node2["file"]

        # Remove all nodes with IDs in ids_to_remove
        for node_type, nodes in self.nodes_by_type.items():
            self.nodes_by_type[node_type] = [node for node in nodes if node["id"] not in ids_to_remove]

        # Add merged nodes to the appropriate node types
        for merged_node in duplicated_nodes:
            ids = set([m.strip() for m in merged_node["id"].split("+")])
            merged_node["file"] = nodes_files[ids.pop()]
            node_type = merged_node["type"]
            self.nodes_by_type[node_type].append(merged_node)

    def __find_possible_duplicates(self):
        """Find possible duplicates for all nodes by type."""
        possible_duplicates = defaultdict(list)
        
        for node_type, nodes in self.nodes_by_type.items():
            # Precompute embeddings for each node
            Helpers.compute_embeddings_batch(self.model, 'keywords', nodes)
            Helpers.compute_embeddings_batch(self.model, 'text', nodes)
            n = len(nodes)
            
            for i, j in combinations(range(n), 2):
                node1, node2 = nodes[i], nodes[j]

                # Calculate Jaccard similarity for keywords
                keyword_jaccard_sim = Helpers.calculate_jaccard_similarity(node1['keywords'], node2['keywords'])
                if keyword_jaccard_sim < self.thresholds['jaccard']:
                    continue
                
                # Calculate embedding similarity for keywords
                keyword_embedding_sim = Helpers.calculate_embedding_similarity(node1['keywords_embedding'], node2['keywords_embedding'])
                if keyword_embedding_sim < self.thresholds['embedding']:
                    continue
                
                # Combine Jaccard and embedding similarity for keywords
                keywords_similarity = (keyword_jaccard_sim * 0.5) + (keyword_embedding_sim * 0.5)
                
                # Calculate cosine similarity between text embeddings
                text_similarity = Helpers.calculate_embedding_similarity(node1['text_embedding'], node2['text_embedding'])
                if text_similarity < self.thresholds['text']:
                    continue
                
                # Final similarity: Weighted combination of keywords and text similarity
                combined_score = (keywords_similarity * 0.5) + (text_similarity * 0.5)
                
                # Append pairs meeting the combined threshold
                if combined_score >= self.thresholds['embedding']:
                    possible_duplicates[node_type].append((node1, node2, combined_score))

        # Remove embeddings to avoid memory issues
        for nodes in self.nodes_by_type.values():
            for node in nodes:
                del node['keywords_embedding']
                del node['text_embedding']
        
        return possible_duplicates

    def __create_llm_prompt_batch(self, duplicate_pairs: Tuple[dict, dict, float]) -> ChatPromptTemplate:
        """Create a structured and concise batch prompt for the LLM to validate duplicates."""

        def escape_curly_braces(text: str) -> str:
            return text.replace("{", "{{").replace("}", "}}")

        system = "You are a knowledge graph assistant tasked with deduplicating nodes extracted from course materials. For each pair of nodes, determine if they are duplicates and merge them if necessary. Respond with a JSON structure containing the merged nodes."

        prompt = """Identify duplicate entities for course {course_name}. For each pair of nodes, determine:
    1. Are they duplicates? (true/false)
    2. If true, create a merged node by combining the best attributes of both.
    3. Do not change the type of the node. It is provided explicitly.
    4. The merged node id should be a combination of the ids of the nodes being merged, separated by + sign.

    Please note that a node of specific type can be found in multiple pairs of specific types. For example, a topic node can be found in multiple pairs of topic nodes. (e.g., topic1-topic2, topic1-topic3, topic2-topic3, etc.) 
    In this case, you need to merge all the duplicated pairs of nodes of the same type, following the same guidelines. The id of the merged node should be a combination of the ids of the nodes being merged, separated by + sign. (e.g., for topic1-topic2, topic1-topic3, topic2-topic3, the merged node id should be topic1_id + topic2_id + topic3_id)
    
    Respond only with this a JSON structure containing the merged nodes. Use this JSON format:
    ```json
    {{
        "merged_nodes": [
            {{
                "id": "node1_id + node2_id",
                "name": "Merged Name",
                "text": "Merged text",
                "keywords": ["keyword1", "keyword2", ...],
                "difficulty": "Merged Difficulty",
                "prerequisites": ["Prerequisite1", "Prerequisite2", ...],
                "type": "node_type"
            }},
            ...
        ]
    }}
    ```

    Here are the node pairs:
    """
        # Concisely list the node pairs
        for idx, (node1, node2, score) in enumerate(duplicate_pairs):
            node1_text = escape_curly_braces(node1['text'])
            node2_text = escape_curly_braces(node2['text'])

            prompt += f"""
    Pair {idx + 1}:
    node1_id: {node1['id']}
    node1_name: {node1['name']}
    node1_text: {node1_text}
    node1_keywords: {', '.join(node1['keywords'])}
    node1_difficulty: {node1.get('difficulty', 'unknown')}
    node1_prerequisites: {', '.join(node1.get('prerequisites', []))}
    node1_type: {node1['type']}

    node2_id: {node2['id']}
    node2_name: {node2['name']}
    node2_text: {node2_text}
    node2_keywords: {', '.join(node2['keywords'])}
    node2_difficulty: {node2.get('difficulty', 'unknown')}
    node2_prerequisites: {', '.join(node2.get('prerequisites', []))}
    node2_type: {node2['type']}

    similarity_score: {round(score, 2)}
    """
        return ChatPromptTemplate.from_messages(
            [
                SystemMessagePromptTemplate.from_template(system), 
                HumanMessagePromptTemplate.from_template(prompt)
            ]
        )
        
