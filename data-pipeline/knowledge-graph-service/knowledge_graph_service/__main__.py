from shared_service.config_llm import LlmEnv
from knowledge_graph_service.main import main

if __name__ == "__main__":
    LlmEnv.set_env()
    main()