from shared_infrastructure.config_llm import LlmEnv
from file_processor.main import main

if __name__ == "__main__":
    LlmEnv.set_env()

    main()