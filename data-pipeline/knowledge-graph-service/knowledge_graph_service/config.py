from pydantic_settings import BaseSettings, SettingsConfigDict

class GraphSettings(BaseSettings):
    neo4j_url: str
    neo4j_user: str
    neo4j_password: str

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

graph_settings = GraphSettings()