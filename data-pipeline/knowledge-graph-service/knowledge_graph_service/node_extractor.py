import logging
from shared_service.markdown_helpers import MarkdownHelper
from langchain_text_splitters import TextSplitter
from langchain.prompts import (
ChatPromptTemplate,
HumanMessagePromptTemplate,
SystemMessagePromptTemplate
)
from shared_service.llm_provider import LLMType, LLMProvider
from typing import Generator
from langchain_core.messages import AIMessage
import uuid

logger = logging.getLogger(__name__)

class NodeExtractor:
    def __init__(self, tokenizer_model:str, llm_model: str, llm_type: LLMType):
        self._llm = LLMProvider(
            tokenizer_model=tokenizer_model,
            llm_model=llm_model,
            llm_type=llm_type
        )
        
        self._prompt_tokens = self.__prompt_token_length()

    def extract_possible_nodes(self, course_name: str, course_overview: str, text: str) -> Generator[dict, None, None]:
        """
        Extract the possible nodes from the given course material text.
        """

        course_tokens = self._llm.count_tokens(course_name)
        course_overview_tokens = self._llm.count_tokens(course_overview)
        text_tokens = self._llm.count_tokens(text)
        context_size = self._llm.get_model_context_window_size()
        
        max_document_length = context_size - course_tokens - course_overview_tokens - self._prompt_tokens
        if max_document_length <= 0:
            raise ValueError("The specified LLM model does not have enough context window size to process the given course material")
        
        chunks = []
        if text_tokens > max_document_length:
            splitter = TextSplitter(
                chunk_overlap=int(max_document_length * 0.2),
                chunk_size=max_document_length,
                length_function=self._llm.count_tokens
            )
            markdown_helper = MarkdownHelper(self._llm.get_tokenizer(), splitter, max_document_length)

            chunks = markdown_helper.chunk_markdown(text)
        else:
            chunks = [text]

        for chunk in chunks:
            chain = (self.__generate_prompt() | self._llm.get_llm())

            response: AIMessage = chain.invoke({
                "course_name": course_name,
                "course_overview": course_overview,
                "text_chunk": chunk
            })

            nodes = LLMProvider.extract_json_from_response(response.content)
            
            for node in nodes["topics"]:
                node["id"] = str(uuid.uuid4())
            for node in nodes["concepts"]:
                node["id"] = str(uuid.uuid4())
            for node in nodes["methods"]:
                node["id"] = str(uuid.uuid4())
            for node in nodes["tools"]:
                node["id"] = str(uuid.uuid4())

            yield nodes

    def __prompt_token_length(self, course_name: str=None, course_overview: str=None, text: str=None) -> int:
        tokens_per_message = 3 * 2 # 3 tokens per message  <|start|>system|human<|message|> * 2 messages (system and human)

        tokens_system = self._llm.count_tokens(self.__system_text)
        tokens_human = 0
        if course_name and course_overview and text:
            tokens_human = self._llm.count_tokens(self.__human_text.format(course_name=course_name, course_overview=course_overview, text_chunk=text))
        else:
            tokens_human = self._llm.count_tokens(self.__human_text)

        return tokens_system + tokens_human + tokens_per_message

    def __generate_prompt(self) -> ChatPromptTemplate:
        """
        Generate a prompt for the knowledge graph extraction.
        """

        return ChatPromptTemplate.from_messages(
            [
                SystemMessagePromptTemplate.from_template(self.__system_text), 
                HumanMessagePromptTemplate.from_template(self.__human_text)
            ]
        )

    __system_text = """
You are tasked with analyzing university-level learning materials to extract **all relevant nodes** required for building a knowledge graph. Nodes must be categorized into **topics**, **concepts**, **methods**, and **tools**, with detailed properties extracted strictly from the provided input. Use the course name, course overview, and learning material chunk as the only basis for your analysis.
"""
    __human_text = """
The input includes special markers (`---START_` and `---STOP_`) to delineate sections:
- **course_name**
- **course_overview**
- **text_chunk**

### **Extraction Guidelines**

#### **1. Node Categories**
Nodes must be exhaustively classified into the following categories:
- **Topics**: High-level subjects or main ideas introduced in the material.
- **Concepts**: Key principles, terms, or ideas supporting or elaborating on topics.
- **Methods**: Techniques, approaches, or processes explicitly described in the material.
- **Tools**: Resources, frameworks, or systems explicitly or implicitly discussed in the material.

---

#### **2. Node Properties**
Each node must include the following properties:
- **Name**: A concise and descriptive title representing the node.
- **Text**: 
  - **Exact Match**: Extracted text must be an exact match to the content provided in the learning material.
  - Include adjacent headings, examples, or diagrams **explicitly referenced** in the material when expanding context.
  - Avoid summarizing, paraphrasing, or adding external content—only use verbatim text from the provided material.
- **Keywords**: Core terms strictly extracted from the text chunk that are central to the node.
- **Difficulty**: Use “basic,” “intermediate,” or “advanced” to describe complexity based on the material’s depth and detail.
- **Prerequisites**: Logical connections to other nodes learners should understand beforehand. Enhance with domain knowledge only when absolutely necessary and explicitly supported by the input.

---

#### **3. Deduplication and Merging Similar Nodes**
- **Identify Redundancies**:
  - If multiple nodes share identical or overlapping **name**, **text**, or **keywords**, they should be reviewed for duplication.
  - Merge nodes that convey the same or overlapping information.
- **Merging Rules**:
  - **Name**: Choose the most representative or concise name.
  - **Text**: Consolidate exact excerpts from all duplicates into a single, comprehensive text while retaining verbatim content.
  - **Keywords**: Include unique keywords from all duplicates, avoiding repetition.
  - **Difficulty**: Use the highest difficulty level among duplicates to reflect the combined complexity.
  - **Prerequisites**: Consolidate prerequisites logically, ensuring no critical connections are omitted.
- **Avoid Over-Merging**:
  - Retain separate nodes if they have distinct purposes, contexts, or significant differences.

---

#### **4. Quality and Completeness**
- **Exhaustiveness**:
  - Capture all relevant items, including nested, minor, or implied elements, ensuring no significant omissions.
- **Logical Structure**:
  - Ensure all relationships (e.g., prerequisites) are coherent and align with the material's flow.
  - Avoid assumptions not supported by the provided material.
- **Text Completeness**:
  - Include surrounding headings, examples, or diagrams explicitly mentioned in the material.
  - Ensure all text is verbatim from the input without rephrasing or omitting important details.

---

### **General Guidelines**
1. **Neutrality**: Ensure the prompt works universally across different course materials without being tied to specific examples.
2. **Consistency**: Maintain uniform formatting, logical flow, and clear categorization across extracted nodes.
3. **Clarity**: Ensure extracted nodes are concise, clear, and aligned with their categories.
4. **Exactness**: Text property must be an exact copy of the corresponding text in the materials.
5. **Deduplication Process**:
   - After initial extraction, review all nodes for potential redundancies.
   - Perform deduplication and merging based on the provided rules to ensure the knowledge graph is streamlined and avoids unnecessary repetition.

---

### **Output Format**
Provide the extracted nodes in the following validated JSON structure:
```json
{{
  "topics": [
    {{
      "name": "string",
      "text": "string",
      "keywords": [
        "string"
      ],
      "difficulty": "string",
      "prerequisites": [
        "string"
      ]
    }}
    // Additional topics...
  ],
  "concepts": [
    {{
      "name": "string",
      "text": "string",
      "keywords": [
        "string"
      ],
      "difficulty": "string",
      "prerequisites": [
        "string"
      ]
    }}
    // Additional concepts...
  ],
  "methods": [
    {{
      "name": "string",
      "text": "string",
      "keywords": [
        "string"
      ],
      "difficulty": "string",
      "prerequisites": [
        "string"
      ]
    }}
    // Additional methods...
  ],
  "tools": [
    {{
      "name": "string",
      "text": "string",
      "keywords": [
        "string"
      ],
      "difficulty": "string",
      "prerequisites": [
        "string"
      ]
    }}
    // Additional tools...
  ]
}}
```

---

### **Instructions for Extraction**
1. **Analyze Thoroughly**:
   - Review the course name, course overview, and text chunk comprehensively.
   - Extract all relevant nodes systematically, ensuring logical alignment with categories and properties.

2. **Expand Context**:
   - Include explicitly mentioned headings, examples, diagrams, or references from the material to enhance node text without paraphrasing.
   - Ensure each node's text provides a complete, contextual, and verbatim representation of the content.

3. **Deduplicate Effectively**:
   - Consolidate similar nodes based on the merging rules.
   - Ensure merged nodes are comprehensive and eliminate redundancy without losing important distinctions.

4. **Ensure Accuracy**:
   - Use only the provided input for text and keywords.
   - Enhance prerequisites only when logical connections demand additional domain knowledge.

---

### Provided Input:
- **Course Name**: `---START_` {course_name} `---STOP_`
- **Course Overview** (markdown format): `---START_` {course_overview} `---STOP_`
- **Learning Material Chunk** (markdown format): `---START_` {text_chunk} `---STOP_`
"""