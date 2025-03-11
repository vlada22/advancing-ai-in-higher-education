import os
import json
from collections import defaultdict
from sentence_transformers import SentenceTransformer, util
from torch import Tensor
from typing import List
import logging

logger = logging.getLogger(__name__)

class Helpers:

    @staticmethod
    def calculate_jaccard_similarity(items1: List[str], items2: List[str]) -> float:
        """Calculate Jaccard similarity between two sets."""
        set1 = set(k.lower().strip() for k in items1)
        set2 = set(k.lower().strip() for k in items2)
        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))
        return intersection / union if union > 0 else 0.0

    @staticmethod
    def compute_embeddings_batch(model: SentenceTransformer, column: str, nodes: List[dict]):
        """Batch precompute embeddings of all nodes."""

        if len(nodes) == 0:
            return
        
        # Extract texts from nodes
        col = nodes[0].get(column)
        if col is None or not all(column in node and isinstance(node[column], (str, list)) for node in nodes):
            raise ValueError(
                f"Column '{column}' not found or contains invalid data types in one or more nodes."
            )

        texts = [
            ' '.join(node[column]) if isinstance(node[column], list) else node[column]
            for node in nodes
        ]

        # Encode texts
        embeddings = model.encode(texts, convert_to_tensor=True)
        # Attach embeddings to each node
        for idx, node in enumerate(nodes):
            node[f'{column}_embedding'] = embeddings[idx]

    @staticmethod
    def calculate_embedding_similarity(embedding1 : Tensor, embedding2: Tensor) -> float:
        """Calculate cosine similarity between two embeddings."""
        return util.cos_sim(embedding1, embedding2).item()

    @staticmethod
    def load_nodes_from_files(course_name: str, folder_path: str) -> defaultdict[list]:
        """
        Load all nodes from JSON files in a specified folder and group them by type.

        Args:
            folder_path (str): Path to the folder containing JSON files.
        """
        nodes_by_type = defaultdict(list)

        for file_name in os.listdir(folder_path):
            if not file_name.endswith('.json') or not file_name.startswith(course_name):
                continue

            file_path = os.path.join(folder_path, file_name)
            try:
                with open(file_path, 'r', encoding="utf-8") as f:
                    data = json.load(f)
                
                # Process nodes by type
                for node_type, nodes in data.items():
                    if node_type in ['topics', 'concepts', 'methods', 'tools']:
                        for node in nodes:
                            if node.get('file') is None:
                                node['file'] = file_name.replace('.json', '')
                            node['type'] = node_type
                        nodes_by_type[node_type].extend(nodes)
            
            except (json.JSONDecodeError, KeyError) as e:
                logger.error(f"Error loading nodes from file {file_path}: {e}")
                raise

        return nodes_by_type