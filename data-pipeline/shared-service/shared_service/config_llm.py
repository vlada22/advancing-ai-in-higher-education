import os
from pydantic_settings import BaseSettings, SettingsConfigDict

class LlmSettings(BaseSettings):
    groq_api_key: str
    huggingfacehub_api_token: str
    azure_openai_api_key: str
    azure_openai_endpoint: str
    openai_api_key: str

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

llm_settings = LlmSettings()

class LlmEnv:
    @staticmethod
    def set_env():
        os.environ["GROQ_API_KEY"] = llm_settings.groq_api_key
        os.environ["HUGGINGFACEHUB_API_TOKEN"] = llm_settings.huggingfacehub_api_token
        os.environ["AZURE_OPENAI_API_KEY"] = llm_settings.azure_openai_api_key
        os.environ["AZURE_OPENAI_ENDPOINT"] = llm_settings.azure_openai_endpoint
        os.environ["OPENAI_API_KEY"] = llm_settings.openai_api_key