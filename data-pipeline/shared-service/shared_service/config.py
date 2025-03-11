from pydantic_settings import BaseSettings, SettingsConfigDict

class SharedSettings(BaseSettings):
    rabbitmq_host: str = "localhost"
    rabbitmq_port: int = 5672
    rabbitmq_user: str = "guest"
    rabbitmq_password: str = "guest"
    
    fastapi_port: int = 8000
    
    qdrant_use_local: bool = True
    qdrant_database_host: str = "localhost"
    qdrant_database_port: int = 6333
    qdrant_cloud_url: str = "http://localhost:6333"
    qdrant_api_key: str = "api_key"
    
    vector_embedding_size: int = 1024
    vector_embedding_model: str = "Alibaba-NLP/gte-large-en-v1.5"
    vector_embedding_model_input_length: int = 512

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

# Load the settings instance
shared_settings = SharedSettings()
