# Advancing AI in Higher Education

## Overview

This repository contains the code and resources supporting our research paper:

> **Advancing AI in Higher Education: A Comparative Study of Large Language Model-Based Agents for Exam Question Generation, Improvement, and Evaluation**  
> *Nikolovski, V., Trajanov, D., & Chorbev, I. (2025). Algorithms, 18(3), 144.*  
> [DOI: 10.3390/a18030144](https://www.mdpi.com/1999-4893/18/3/144)

In this study, we propose a **systematic framework** that leverages Large Language Models (LLMs) to address exam-related tasks, including:

- **Exam Question Generation:** Crafting exam questions aligned with course-specific learning objectives  
- **Question Improvement:** Refining clarity and difficulty levels of existing items  
- **Evaluation:** Using a meta-evaluator—backed by human experts—to assess each question’s alignment and the explanation quality provided by the AI

Research spanned **four university courses** (two theory-focused and two application-focused) to cover a range of cognitive levels per Bloom’s taxonomy. We employed robust analytical methods (including **mixed-effects modeling**) to evaluate each agent’s performance and systematically compare them.

---

## How to Cite

If you use our framework, code, or findings in your research or applications, please cite the original paper:

```bibtex
@Article{a18030144,
  AUTHOR = {Nikolovski, Vlatko and Trajanov, Dimitar and Chorbev, Ivan},
  TITLE = {Advancing AI in Higher Education: A Comparative Study of Large Language Model-Based Agents for Exam Question Generation, Improvement, and Evaluation},
  JOURNAL = {Algorithms},
  VOLUME = {18},
  YEAR = {2025},
  NUMBER = {3},
  ARTICLE-NUMBER = {144},
  URL = {https://www.mdpi.com/1999-4893/18/3/144},
  ISSN = {1999-4893},
  ABSTRACT = {The transformative capabilities of large language models (LLMs) are reshaping educational assessment and question design in higher education. This study proposes a systematic framework for leveraging LLMs to enhance question-centric tasks: aligning exam questions with course objectives, improving clarity and difficulty, and generating new items guided by learning goals. The research spans four university courses—two theory-focused and two application-focused—covering diverse cognitive levels according to Bloom’s taxonomy. A balanced dataset ensures representation of question categories and structures. Three LLM-based agents—VectorRAG, VectorGraphRAG, and a fine-tuned LLM—are developed and evaluated against a meta-evaluator, supervised by human experts, to assess alignment accuracy and explanation quality. Robust analytical methods, including mixed-effects modeling, yield actionable insights for integrating generative AI into university assessment processes. Beyond exam-specific applications, this methodology provides a foundational approach for the broader adoption of AI in post-secondary education, emphasizing fairness, contextual relevance, and collaboration. The findings offer a comprehensive framework for aligning AI-generated content with learning objectives, detailing effective integration strategies, and addressing challenges such as bias and contextual limitations. Overall, this work underscores the potential of generative AI to enhance educational assessment while identifying pathways for responsible implementation.},
  DOI = {10.3390/a18030144}
}
```

---

## Project Components

### 1. file-processor

A **Python-based service** that converts PDF course materials to **Markdown format** suitable for ingestion by LLMs. It uses **Google’s Gemini Flash** multimodal LLM to:

- Extract text and layout from PDFs.  
- Preserve headings, figures, and overall document structure.  
- Prepare standardized Markdown files ready for subsequent chunking and embedding.

**Quick start**:
```bash
poetry run python -m file_processor
```

---

### 2. aspire

A **.NET Aspire**-based **orchestration system** that coordinates the entire microservices architecture. It manages:

- **Service discovery** and inter-service communication  
- **Configuration and startup sequences** (e.g., launching file-processor, files-service, etc.)  
- **Monitoring/health checks** to ensure that all pipelines are running smoothly

**Quick start**:
```bash
cd aspire
dotnet run
```

Once the pipeline is up and running via `aspire`, you can push files for processing using a script like:

```bash
./upload_materials.sh ./path course_name content_type
```

Each line uploads a particular directory of course materials (e.g., `operating_systems`) under a course label and content type (`lecture`, `overview`, etc.), handing them off to the pipeline for PDF→Markdown transformation, chunking, and embedding.

Example usage:
```bash
./upload_materials.sh ./operating_systems operating_systems lecture
./upload_materials.sh ./operating_systems_overview operating_systems overview
```

---

### 3. files-service

A microservice that handles **file operations**:

- **File uploads, storage management, and format validation**  
- **REST API endpoints** that other services use to request or store document data  
- **Caching and concurrency** logic for large or repeated file operations

---

### 4. ingestion-service

Processes Markdown documents from file-service through a pipeline that includes:

1. **Cleaning and Preprocessing** (e.g., fix spacing, remove extraneous metadata)  
2. **Chunking** text into smaller, coherent units for embedding  
3. **Embedding** each chunk with LLM-based or specialized embedding models  
4. **Storing** embeddings in [Qdrant](https://qdrant.tech/) for vector retrieval and the raw text in parallel for fallback or alternative queries

---

### 5. knowledge-graph-service

Constructs and maintains a **Knowledge Graph** around course materials:

- Uses LLMs to **detect entity “nodes”** across text chunks  
- Performs **entity resolution** to unify duplicates  
- Establishes relationships in **Neo4j**, enabling advanced queries across concept maps

**Quick start**:
```bash
poetry run python -m knowledge_graph_service
```

---

### 6. shared-service

A **shared library** containing **common utilities** and **helper functions**:

- Markdown processing (normalizing headings, removing extraneous whitespace)  
- Vector/embedding client wrappers  
- Configuration management and standardized data schemas

---

## Additional Components

### fine-tunning

Contains **Jupyter notebooks** demonstrating how to **fine-tune LLMs** (e.g., Llama 3) for domain-specific educational tasks. These notebooks detail:

- Training-data preparation (selecting relevant text, labeling, etc.)  
- Parameter configuration and model adaptation strategies  
- Evaluation metrics for verifying alignment and performance on specialized educational content

---

### scripts

A set of **utility scripts** for operations and maintenance. Examples include:

- **upload_courses.sh** and **upload_materials.sh** for batch uploads or bulk file processing  
- Potential data migration or system check scripts  

These help automate day-to-day management or debugging workflows.

---

Below is an updated README snippet you can add or adapt, emphasizing the need for each microservice (or each directory) to have its own `.env` file before running:

---

## Environment Configuration

Each microservice uses [Pydantic Settings](https://docs.pydantic.dev/latest/usage/pydantic_settings/) to load environment variables from a local `.env` file. **Before** running any of the services, ensure a valid `.env` file is located in each relevant project directory (e.g., `file-processor/`, `files-service/`, etc.).

A minimal sample `.env` (covering shared and LLM settings) looks like this:

```plaintext
# RabbitMQ
RABBITMQ_HOST=localhost
RABBITMQ_PORT=5672
RABBITMQ_USER=guest
RABBITMQ_PASSWORD=guest

# FastAPI
FASTAPI_PORT=8000

# Qdrant
QDRANT_USE_LOCAL=true
QDRANT_DATABASE_HOST=localhost
QDRANT_DATABASE_PORT=6333
QDRANT_CLOUD_URL=http://localhost:6333
QDRANT_API_KEY=api_key

# Embedding Model
VECTOR_EMBEDDING_SIZE=1024
VECTOR_EMBEDDING_MODEL=Alibaba-NLP/gte-large-en-v1.5
VECTOR_EMBEDDING_MODEL_INPUT_LENGTH=512

# LLM Credentials
GROQ_API_KEY=<YOUR_GROQ_API_KEY>
HUGGINGFACEHUB_API_TOKEN=<YOUR_HUGGINGFACEHUB_API_TOKEN>
AZURE_OPENAI_API_KEY=<YOUR_AZURE_OPENAI_API_KEY>
AZURE_OPENAI_ENDPOINT=https://<YOUR_AZURE_OPENAI_RESOURCE_NAME>.openai.azure.com/
OPENAI_API_KEY=<YOUR_OPENAI_API_KEY>
```

> **Important**:  
> - Adjust the values to match your environment.   
> - Different services may have additional or distinct variables, so make sure each `.env` file is tailored to that specific service’s needs.

---

## Technologies and Tools

- **LLMs**: Integrations with Google Gemini, Groq, OpenAI, Azure OpenAI, and Anthropic (Claude)  
- **Data Storage**: Qdrant for vector similarity search; Neo4j for knowledge graph storage and querying  
- **Orchestration**: .NET Aspire for microservices coordination  
- **Python Ecosystem**: Poetry for dependency management, Pydantic for data validation, ByteWax for scheduling, Jupyter for iterative development  
- **Containerization**: Docker for consistent builds and deployments

---

## License

This project is released under the [MIT License](LICENSE). Please note that if your use of this code relies on external LLM APIs or dependencies, you must also adhere to their respective licenses and terms.

---

## Final Notes

We appreciate your interest in our research! If you have feedback, suggestions, or would like to contribute, feel free to open an issue or submit a pull request. Together, we can continue to advance the role of AI in higher-education assessment.