from shared_service.config import shared_settings as settings
from langchain.text_splitter import MarkdownHeaderTextSplitter

class MarkdownHelper:
    def __init__(self, tokenizer, splitter, token_length):
        self._tokenizer = tokenizer
        self._splitter = splitter
        self._token_length = token_length

    def chunk_markdown(self, text: str) -> list[str]:
        markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("#", "Header 1"),("##", "Header 2"),("###", "Header 3"),("####", "Header 4"),("#####", "Header 5"),("######", "Header 6")],
            strip_headers=False,
        )

        md_splits = markdown_splitter.split_text(text)

        chunks = []
        current_text = ""

        for doc in md_splits:
            new_text = f"{current_text}\n{doc.page_content}" if current_text else doc.page_content

            if self.__is_valid_length(new_text, self._tokenizer):
                current_text = new_text
            else:
                if current_text:
                    if self.__is_valid_length(current_text, self._tokenizer):
                        chunks.append(current_text)
                    else:
                        chunks.extend(self.__split_large_chunk(current_text))
                current_text = doc.page_content

        if current_text:
            if self.__is_valid_length(current_text, self._tokenizer):
                chunks.append(current_text)
            else:
                chunks.extend(self.__split_large_chunk(current_text))

        return chunks

    def __is_valid_length(self, text: str, tokenizer) -> bool:
        return len(tokenizer.encode(text)) <= self._token_length
    
    def __split_large_chunk(self, text: str) -> list[str]:
        # Fallback to recursively split large text
        return self._splitter.split_text(text)