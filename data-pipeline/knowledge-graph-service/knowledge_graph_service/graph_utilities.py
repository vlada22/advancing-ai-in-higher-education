from pydantic import BaseModel, Field
from typing import List, Dict, Any, Callable, Optional
from collections import defaultdict
from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser
from langchain_community.graphs.graph_document import GraphDocument, Node, Relationship
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    PromptTemplate,
    SystemMessagePromptTemplate
)
import uuid
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import logging

logger = logging.getLogger(__name__)

class _ConceptJ(BaseModel):
    name: str = Field(..., title="Name of the concept")
    description: str = Field(..., title="A concise description of the concept")

class _TopicJ(BaseModel):
    name: str = Field(..., title="Name of the topic")
    summary: str = Field(..., title="A concise description of the topic")
    concepts: Optional[List[_ConceptJ]] = []

class _ToolJ(BaseModel):
    name: str = Field(..., title="Name of the tool")
    description: str = Field(..., title="A concise description of the tool and its usage")

class _MethodJ(BaseModel):
    name: str = Field(..., title="Name of the method")
    description: str = Field(..., title="A detailed explanation of the method")
    example: str = Field(..., title="An example of the method's application in the context of the course")

class _LLMJsonOutput(BaseModel):
    topics: Optional[List[_TopicJ]] = []
    tools: Optional[List[_ToolJ]] = []
    methods: Optional[List[_MethodJ]] = []

class Concept(BaseModel):
    id: str
    name: str
    description: str

class Topic(BaseModel):
    id: str
    name: str
    summary: str
    concepts: List[Concept]

class Tool(BaseModel):
    id: str
    name: str
    description: str

class Method(BaseModel):
    id: str
    name: str
    description: str
    example: str

class CourseDocumentChunk(BaseModel):
    id: str
    text: str
    position: int
    topics: List[Topic]
    tools: List[Tool]
    methods: List[Method]

class CourseDocument(BaseModel):
    id: str
    name: str
    chunks: List[CourseDocumentChunk]

class CourseStatistics(BaseModel):
    num_documents: int
    num_chunks: int
    chunks_per_document: Dict[str, int]
    topics_per_document: Dict[str, int]
    concepts_per_document: Dict[str, int]
    tools_per_document: Dict[str, int]
    methods_per_document: Dict[str, int]
    topics_per_chunk: Dict[str, int]
    concepts_per_chunk: Dict[str, int]
    tools_per_chunk: Dict[str, int]
    methods_per_chunk: Dict[str, int]

class GraphUtility:
    """
    Utility class for generating knowledge graphs from course material.
    This class provides functions to extract structured information from course content.
    """
    def __init__(self, course_name: str, course_overview: str, llm: BaseChatModel) -> None:
        self._course_name = course_name
        self._course_overview = course_overview
        self._llm = llm
        self._embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        self._prompt = _create_llm_unstructured_output_prompt(
            course_name=course_name,
            course_overview=course_overview
        )

    def process_course_documents(self, course_documents: List[CourseDocument], threshold_similarity: float) -> GraphDocument:
        return _process_course_documents(
            course_documents=course_documents,
            threshold_similarity=threshold_similarity,
            course_id=f"course_{uuid.uuid4()}",
            course_name=self._course_name,
            course_overview=self._course_overview,
            embedding_func=self._embed_text
        )

    def process_document_chunk(self, position:int, content_chunk: str) -> CourseDocumentChunk:
        parser = PydanticOutputParser(pydantic_object=_LLMJsonOutput)
        chain = self._prompt | self._llm | parser
        output: _LLMJsonOutput = chain.invoke({"text_chunk": content_chunk})

        return CourseDocumentChunk(
            id=f"chunk_{uuid.uuid4()}",
            position=position,
            text=content_chunk,
            topics= [Topic(
                id=f"topic_{uuid.uuid4()}",
                name=self._normalize_name(topic.name),
                summary=topic.summary,
                concepts=[Concept(
                    id=f"concept_{uuid.uuid4()}",
                    name=self._normalize_name(concept.name),
                    description=concept.description,
                ) for concept in topic.concepts]
            ) for topic in output.topics],
            tools=[Tool(
                id=f"tool_{uuid.uuid4()}",
                name=self._normalize_name(tool.name),
                description=tool.description,
            ) for tool in output.tools],
            methods=[Method(
                id=f"method_{uuid.uuid4()}",
                name=self._normalize_name(method.name),
                description=method.description,
                example=method.example,
            ) for method in output.methods]
        )
    
    def generate_statistics(self, documents: List[CourseDocument]) -> CourseStatistics:
        num_documents = len(documents)
        num_chunks = sum([len(doc.chunks) for doc in documents])
        chunks_per_document = {doc.name: len(doc.chunks) for doc in documents}
        topics_per_document = defaultdict(int)
        concepts_per_document = defaultdict(int)
        tools_per_document = defaultdict(int)
        methods_per_document = defaultdict(int)
        topics_per_chunk = defaultdict(int)
        concepts_per_chunk = defaultdict(int)
        tools_per_chunk = defaultdict(int)
        methods_per_chunk = defaultdict(int)

        for doc in documents:
            for chunk in doc.chunks:
                topics_per_chunk[chunk.id] = len(chunk.topics)
                concepts_per_chunk[chunk.id] = sum([len(topic.concepts) for topic in chunk.topics])
                tools_per_chunk[chunk.id] = len(chunk.tools)
                methods_per_chunk[chunk.id] = len(chunk.methods)

            topics_per_document[doc.name] = sum([len(chunk.topics) for chunk in doc.chunks])
            concepts_per_document[doc.name] = sum([len(topic.concepts) for chunk in doc.chunks for topic in chunk.topics])
            tools_per_document[doc.name] = sum([len(chunk.tools) for chunk in doc.chunks])
            methods_per_document[doc.name] = sum([len(chunk.methods) for chunk in doc.chunks])

        return CourseStatistics(
            num_documents=num_documents,
            num_chunks=num_chunks,
            chunks_per_document=chunks_per_document,
            topics_per_document=topics_per_document,
            concepts_per_document=concepts_per_document,
            tools_per_document=tools_per_document,
            methods_per_document=methods_per_document,
            topics_per_chunk=topics_per_chunk,
            concepts_per_chunk=concepts_per_chunk,
            tools_per_chunk=tools_per_chunk,
            methods_per_chunk=methods_per_chunk
        )
    
    def _normalize_name(self, name: str) -> str:
        return name.strip().lower()
    
    def _embed_text(self, text: str) -> np.ndarray:
        return self._embedding_model.encode(text)
    

def _create_llm_unstructured_output_prompt(
    course_name: str,
    course_overview: str,
) -> ChatPromptTemplate:
    text_system = """
    You are an AI assistant tasked with analyzing a chunk of course material from the course "{course_name}". 
    Your goal is to extract relevant topics, concepts, tools, and methods from the provided chunk, **using only the information present in the text**. Ensure that your extraction aligns with the course's objectives and learning outcomes as provided in the course overview.
    The topics, concepts, tools, and methods should be coherent and well-structured, reflecting the key elements of the course material. Since this is a chunk-based analysys, the names of the topics, concepts, tools, and methods should maintain consistency throughout the whole course.
    The output will be used to create a knowledge graph for the course, so accuracy and relevance are crucial.
    
    **Important Notes:**
    - Do **not** add any explanations, comments, or additional text.
    - Only provide the extracted information in valid JSON format.
    
    **Course Overview:**
    {course_overview}
    """
    system_prompt = PromptTemplate(
        template=text_system,
        partial_variables={
            "course_name": course_name,
            "course_overview": course_overview,
        }
    )
    system_message_prompt = SystemMessagePromptTemplate(
        prompt=system_prompt,
    )

    parser = JsonOutputParser(pydantic_object=_LLMJsonOutput)

    text_human = """
    Please analyze the following course material chunk and extract key information according to the instructions below.

    ---

    **Course Material Chunk:**

    {text_chunk}

    ---

    #### **Instructions:**

    1. **Topics**:
    - Identify the main topics covered in this chunk.
    - For each topic, provide:
        - **Name**: The topic's name.
        - **Summary**: A concise description capturing its relevance to the course.

    2. **Concepts**:
    - For each topic, list the key concepts.
    - For each concept, provide:
        - **Name**: The concept's name.
        - **Description**: A clear and concise explanation.

    3. **Tools**:
    - Identify any tools (software, hardware, or techniques) mentioned in the chunk.
    - For each tool, provide:
        - **Name**: The tool's name.
        - **Description**: A brief explanation of what it is and how it is used in the context of the course material.

    4. **Methods**:
    - Identify any methods or strategies discussed in the chunk.
    - For each method, provide:
        - **Name**: The method's name.
        - **Description**: A detailed explanation of how the method works.
        - **Example**: Include an example illustrating its application, **if available in the chunk**.

    #### **Important Guidelines**:

    - **Use Only the Provided Text**: Do **not** add information that is not present in the course material chunk. Avoid making assumptions or inferences beyond the given text.
    - **Consistency**: Use consistent naming conventions throughout. Ensure that names of topics, concepts, tools, and methods are extracted accurately and consistently.
    - **Accuracy and Relevance**: Ensure that the extracted information is precise, accurate, and directly relevant to the course objectives.
    - **Formatting**: Present the extracted information in the specified JSON format. Validate the JSON to ensure it is syntactically correct and free of errors.
    - **JSON Only**: Output only the JSON object as specified.
    - **No Additional Text**: Do not include any explanations, comments, or tags before or after the JSON output.

    ### **Output Format**:
    {format_instructions}
"""
    human_prompt = PromptTemplate(
        template=text_human,
        input_variables=["text_chunk"],
        partial_variables={
            "format_instructions": parser.get_format_instructions()
        }
    )
    humman_message_prompt = HumanMessagePromptTemplate(
        prompt=human_prompt,
    )

    return ChatPromptTemplate.from_messages(
        [system_message_prompt, humman_message_prompt]
    )

def _process_course_documents(
    course_documents: List[CourseDocument],
    threshold_similarity: float,
    course_id: str,
    course_name: str,
    course_overview: str,
    embedding_func: Callable[[str], np.ndarray]
) -> GraphDocument:
    
    # Dictionaries to hold unique entities across all documents
    unique_topics: Dict[str, Topic] = {}
    unique_concepts: Dict[str, Concept] = {}
    unique_tools: Dict[str, Tool] = {}
    unique_methods: Dict[str, Method] = {}

    nodes: List[Node] = []
    relationships: List[Relationship] = []
    node_lookup: Dict[str, Node] = {}

     # Mappings for USED_IN relationships
    tool_topic_map: Dict[str, set] = defaultdict(set)  # tool_id -> set of topic_ids
    method_topic_map: Dict[str, set] = defaultdict(set)  # method_id -> set of topic_ids

     # Create a set to track all IDs created
    created_ids = set()
    # Helper function to log duplicates
    def log_duplicate_id(entity_type, entity_id):
        logger.warning(f"Duplicate ID found for {entity_type} with id: {entity_id}")

    # Step 0: Create Course Node (cannot duplicate)
    course_node = Node(
        id=course_id,
        type="Course",
        properties={
            'name': course_name,
            'overview': course_overview
        }
    )
    nodes.append(course_node)
    node_lookup[course_id] = course_node

    # Step 1: Process Documents
    for doc in course_documents:
        doc_id = doc.id or str(uuid.uuid4())
        doc.id = doc_id

        # Add Document node (cannot duplicate)
        document_node = Node(
            id=doc_id,
            type="Document",
            properties={
                'title': doc.name,
                'type': 'PDF'
            }
        )
        nodes.append(document_node)
        node_lookup[doc_id] = document_node

        # Create HAS_DOCUMENT relationship from Course to Document
        relationships.append(
            Relationship(
                source=course_node,
                target=document_node,
                type="HAS_DOCUMENT",
                properties={}
            )
        )

        # Process Chunks in the document (cannot duplicate)
        for chunk in doc.chunks:
            chunk_id = chunk.id or str(uuid.uuid4())
            chunk.id = chunk_id

            # Add chunk to unique_chunks if not already added
            chunk_node = Node(
                id=chunk_id,
                type="Chunk",
                properties={
                    'text': chunk.text,
                    'position': chunk.position
                }
            )
            nodes.append(chunk_node)
            node_lookup[chunk_id] = chunk_node

            # Create HAS_CHUNK relationship from Document to Chunk
            relationships.append(
                Relationship(
                    source=document_node,
                    target=chunk_node,
                    type="HAS_CHUNK",
                    properties={}
                )
            )

            # Process Topics in the chunk (ensure unique topics)
            for topic in chunk.topics:
                topic_key = f"{topic.name}_{chunk_id}"
                if topic_key not in unique_topics:
                    unique_topics[topic_key] = topic
                    topic_id = topic.id or str(uuid.uuid4())
                    topic.id = topic_id

                    # Create Topic node
                    topic_node = Node(
                        id=topic_id,
                        type="Topic",
                        properties={
                            'name': topic.name,
                            'summary': topic.summary
                        }
                    )
                    nodes.append(topic_node)
                    node_lookup[topic_id] = topic_node

                relationships.append(
                    Relationship(
                        source=chunk_node,
                        target=node_lookup[unique_topics[topic_key].id],
                        type="COVERS",
                        properties={}
                    )
                )

                # Process Concepts within the Topic
                for concept in topic.concepts:
                    concept_key = f"{concept.name}_{chunk_id}"
                    if concept_key not in unique_concepts:
                        unique_concepts[concept_key] = concept
                        concept_id = concept.id or str(uuid.uuid4())
                        concept.id = concept_id

                        # Create Concept node
                        concept_node = Node(
                            id=concept_id,
                            type="Concept",
                            properties={
                                'name': concept.name,
                                'description': concept.description
                            }
                        )
                        nodes.append(concept_node)
                        node_lookup[concept_id] = concept_node

                    relationships.append(
                        Relationship(
                            source=node_lookup[unique_topics[topic_key].id],
                            target=node_lookup[unique_concepts[concept_key].id],
                            type="INCLUDES_CONCEPT",
                            properties={}
                        )
                    )

            # Process Tools in the chunk
            for tool in chunk.tools:
                tool_key = f"{tool.name}_{chunk_id}"
                if tool_key not in unique_tools:
                    unique_tools[tool_key] = tool
                    tool_id = tool.id or str(uuid.uuid4())
                    tool.id = tool_id

                    # Create Tool node
                    tool_node = Node(
                        id=tool_id,
                        type="Tool",
                        properties={
                            'name': tool.name,
                            'description': tool.description
                        }
                    )
                    nodes.append(tool_node)
                    node_lookup[tool_id] = tool_node

                relationships.append(
                    Relationship(
                        source=chunk_node,
                        target=node_lookup[unique_tools[tool_key].id],
                        type="USES_TOOL",
                        properties={}
                    )
                )

                # Build Tool to Topic mapping for USED_IN relationships
                for topic_id in [t.id for t in chunk.topics]:
                    tool_topic_map[tool.id].add(topic_id)

            # Process Methods in the chunk
            for method in chunk.methods:
                method_key = f"{method.name}_{chunk_id}"
                if method_key not in unique_methods:
                    unique_methods[method_key] = method
                    method_id = method.id or str(uuid.uuid4())
                    method.id = method_id

                    # Create Method node
                    method_node = Node(
                        id=method_id,
                        type="Method",
                        properties={
                            'name': method.name,
                            'description': method.description,
                            'example': method.example
                        }
                    )
                    nodes.append(method_node)
                    node_lookup[method_id] = method_node

                relationships.append(
                    Relationship(
                        source=chunk_node,
                        target=node_lookup[unique_methods[method_key].id],
                        type="USES_METHOD",
                        properties={}
                    )
                )

                # Build Method to Topic mapping for USED_IN relationships
                for topic_id in [t.id for t in chunk.topics]:
                    method_topic_map[method.id].add(topic_id)

    # Step 2: Establish global RELATED_TO relationships using embeddings
    # Function to compute RELATED_TO relationships for a given entity type
    def establish_related_to(entities: Dict[str, Any], embeddings_func: Callable[[BaseModel], np.ndarray]):
        entity_list = list(entities.values())
        embeddings = np.array([embeddings_func(entity) for entity in entity_list])
        ids = [entity.id for entity in entity_list]

        # Compute cosine similarity matrix
        similarity_matrix = cosine_similarity(embeddings)

        # Create RELATED_TO relationships
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                similarity = similarity_matrix[i][j]
                if similarity > threshold_similarity:
                    relationships.append(
                        Relationship(
                            source=node_lookup[ids[i]],
                            target=node_lookup[ids[j]],
                            type="RELATED_TO",
                            properties={
                                'similarity': float(similarity)
                            }
                        )
                    )

    # Establish RELATED_TO relationships for each entity type
    establish_related_to(unique_topics, lambda topic: embedding_func(topic.name + topic.summary))
    establish_related_to(unique_concepts, lambda concept: embedding_func(concept.name + concept.description))
    establish_related_to(unique_tools, lambda tool: embedding_func(tool.name + tool.description))
    establish_related_to(unique_methods, lambda method: embedding_func(method.name + method.description + method.example))

    # Step 3: Establish USED_IN relationships between Tools/Methods and Topics
    # For Tools
    for tool_id, topic_ids in tool_topic_map.items():
        tool_node = node_lookup[tool_id]
        for topic_id in topic_ids:
            topic_node = node_lookup[topic_id]
            relationships.append(
                Relationship(
                    source=tool_node,
                    target=topic_node,
                    type="USED_IN",
                    properties={}
                )
            )

    # For Methods
    for method_id, topic_ids in method_topic_map.items():
        method_node = node_lookup[method_id]
        for topic_id in topic_ids:
            topic_node = node_lookup[topic_id]
            relationships.append(
                Relationship(
                    source=method_node,
                    target=topic_node,
                    type="USED_IN",
                    properties={}
                )
            )

    # Step 4: Return the GraphDocument
    graph_document = GraphDocument(
        nodes=nodes,
        relationships=relationships,
        source=Document(
            page_content=course_name,
            metadata={
                'course_name': course_name,
                'course_overview': course_overview
            }
        )
    )
    return graph_document
