import logging
import tiktoken
from transformers import AutoTokenizer
from langchain_core.messages import AIMessage
from enum import Flag, auto
from langchain_openai import AzureChatOpenAI, ChatOpenAI
from langchain_groq import ChatGroq
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
import tiktoken
import transformers
import re
import json
import json_repair

logger = logging.getLogger(__name__)

class LLMType(Flag):
    OPENAI = auto()
    GROQ = auto()
    HUGGINGFACE = auto()
    OPENAI_AZURE = auto()

class LLMProvider:
    def __init__(self, tokenizer_model:str, llm_model: str, llm_type: LLMType):
        self._llm = None
        self._tokenizer = None
        if llm_type == LLMType.OPENAI:
            self._tokenizer = tiktoken.encoding_for_model(tokenizer_model)
            self._llm = ChatOpenAI(
                model=llm_model,
                temperature=0,
                timeout=None,
                max_completion_tokens=None,
            )
        elif llm_type == LLMType.OPENAI_AZURE:
            self._tokenizer = tiktoken.encoding_for_model(tokenizer_model)
            self._llm = AzureChatOpenAI(
                azure_deployment=llm_model,
                api_version="2024-08-01-preview",
                temperature=0,
                max_tokens=None,
                timeout=None,
                max_retries=2,
            )
        elif llm_type == LLMType.HUGGINGFACE:
            self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_model)
            llm = HuggingFaceEndpoint(
                repo_id=llm_model,
                task="text-generation",
                max_new_tokens=10000,
                do_sample=False,
                repetition_penalty=1.03
            )
            self._llm = ChatHuggingFace(llm=llm)
        elif llm_type == LLMType.GROQ:
            self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_model)
            self._llm = ChatGroq(
                model=llm_model,
                temperature=0,
                max_tokens=None,
                timeout=None,
                max_retries=2
            )
        else:
            raise ValueError("Invalid LLM type")
        
    # Count the number of tokens in the text
    def count_tokens(self, text: str) -> int:
        tokens = self._tokenizer.encode(text)
        return len(tokens)
    
    def get_llm(self):
        return self._llm
    
    def get_tokenizer(self):
        return self._tokenizer
    
    def get_model_context_window_size(self) -> int:
        tokenizer = self._tokenizer
        if isinstance(tokenizer, transformers.AutoTokenizer | transformers.PreTrainedTokenizer | transformers.PreTrainedTokenizerFast | transformers.PreTrainedTokenizerBase):
            return tokenizer.model_max_length
        elif isinstance(tokenizer, tiktoken.Encoding):
            return tokenizer.max_token_value
        else:
            raise ValueError("Invalid tokenizer type")
        
    @staticmethod
    def extract_json_from_response(response):
        try:
            # Attempt to find the part of the response that is wrapped in ```json ``` block
            json_match = re.search(r"```json\s*(\{.*?\})\s*```", response, re.DOTALL)

            if json_match:
                # Extract the JSON string inside the ```json``` block
                json_str = json_match.group(1)
            else:
                # If there's no ```json``` block, attempt to extract the first JSON-like content directly
                json_start = response.find("{")
                json_end = response.rfind("}") + 1
                json_str = response[json_start:json_end]

            # Repair the JSON string if it's broken
            result = json_repair.repair_json(json_str, return_objects=True)
            
            return result[0] if isinstance(result, tuple) else result

        except Exception as er:
            # Output error details and the problematic JSON string
            print(f"Output: {response}")
            print(f"Error: {er}")
            print("------")
            return {}

