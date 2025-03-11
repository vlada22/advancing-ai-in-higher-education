import base64
import io
import fitz
from PIL import Image
from typing import List, Dict
from shared_infrastructure.llm_provider import LLMProvider, LLMType
from langchain_core.messages import HumanMessage
from langchain_core.documents import Document
import logging
import time

logger = logging.getLogger(__name__)

class DocumentLoader:
    def __init__(self, tokenizer_model: str, llm_model: str, llm_type: LLMType, debug: bool = False):
        self._llm_provider = LLMProvider(
            tokenizer_model=tokenizer_model,
            llm_model=llm_model,
            llm_type=llm_type,
            debug=debug
        )
        self._prompt = self.__prompt_for_text()
        self._max_retries = 2

    def process_pdf_file(self, pdf_path: str, batch: int = 1, page: int = 0, single_page: bool = False):
        logger.info(f"Processing PDF: {pdf_path}")

        pages = self.convert_pdf_to_images(pdf_path)
        if page > 0 and single_page:
            pages = [pages[page]]
        elif page > 0:
            pages = pages[page:]

        number_of_processed_batches = 0
        for items in [pages[i:i + batch] for i in range(0, len(pages), batch)]:
            # Prepare message content for multiple images with absolute page numbers
            content = [{"type": "text", "text": self._prompt}]
            for idx, img_b64 in enumerate(items):
                content.append({
                    "type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                })
            
            message = HumanMessage(content=content)

            attempt = 0
            while attempt < self._max_retries:
                try:
                    logger.info(f"Processing batch {number_of_processed_batches} with {len(items)} items (attempt {attempt})")
                    response = self._llm_provider.get_llm().invoke([message])
                    logger.info(f"Response: {response}")
                    document = Document(
                        page_content=response.content.strip(),
                        metadata={"source": pdf_path, "page_from": number_of_processed_batches * batch + 1, "page_to": number_of_processed_batches * batch + len(items)} 
                    )
                    yield document

                    break
                except Exception as e:
                    attempt += 1
                    if attempt < self._max_retries:
                        logger.error(f"Error processing batch {number_of_processed_batches} with {len(items)} items : (attempt {attempt})")
                        logger.error(f"Error: {e}")
                        time.sleep(65)
                    else:
                        raise e

            number_of_processed_batches += 1
            

    def process_pdf(self, pdf_path: str, batch: int = 1, page: int = 0, single_page: bool = False):
        logger.info(f"Processing PDF: {pdf_path}")

        pages = self.convert_pdf_to_images(pdf_path)
        if page > 0 and single_page:
            pages = [pages[page]]
        elif page > 0:
            pages = pages[page:]

        for i in range(0, len(pages), batch):
            page_batch = pages[i:i + batch]
            attempt = 0

            # Prepare message content for multiple images with absolute page numbers
            content = [{"type": "text", "text": self._prompt}]
            for idx, img_b64 in enumerate(page_batch):
                absolute_page_number = page + i + idx + 1
                content.append({
                    "type": "text",
                    "text": f"Page {absolute_page_number}:",
                })
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                })

            message = HumanMessage(content=content)

            while attempt < self._max_retries:
                try:
                    logger.info(f"Processing batch starting at page {i + 1} (attempt {attempt})")
                    response = self._llm_provider.get_llm().invoke([message])

                    # Split the response content into individual page contents
                    response_text = response.content
                    page_contents = response_text.strip().split('\n---\n')

                    # Check if the number of page contents matches the number of pages in the batch
                    if len(page_contents) != len(page_batch):
                        logger.warning(
                            f"Number of pages in response ({len(page_contents)}) does not match number of pages sent ({len(page_batch)})."
                        )

                    # Prepare documents for this batch
                    documents = []
                    for idx, page_content in enumerate(page_contents):
                        document = Document(
                            page_content=page_content.strip(),
                            metadata={"source": pdf_path, "page": i + idx + 1}
                        )
                        documents.append(document)

                    # Yield the processed batch of documents
                    yield documents
                    break
                except Exception as e:
                    attempt += 1
                    if attempt < self._max_retries:
                        logger.error(f"Error processing batch starting at page {i + 1} : (attempt {attempt})")
                        time.sleep(65)
                    else:
                        raise e

    def convert_pdf_to_images(self, document_path: str) -> List[str]:
        document = fitz.open(document_path)
        images = []
        for page_number in range(document.page_count):
            #logger.info(f"Converting page {page_number + 1} of {document.page_count}")
            page = document.load_page(page_number)
            pix = page.get_pixmap()
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

            buffer = io.BytesIO()
            img.save(buffer, format="JPEG")
            img_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
            images.append(img_b64)

        logger.info(f"Converted PDF to images: {document_path} pages: ({len(images)})")
            
        return images
    
    @staticmethod
    def __prompt_for_text() -> str:
        prompt = """
    I have uploaded one or more pages from a PDF that were converted into images. Please process each page as follows:

    1. Extract all text found on each page, including titles, descriptions, labels, or body text.
    2. If a page contains a chart, graph, or other visual data representation, provide only a concise text summary of the key information directly after the visual element appears in the layout. **Do not embed images or use base64-encoded images. Only describe the visual content in words.**
    3. For any mathematical expressions or formulas detected, use LaTeX formatting in display mode with \\[ ... \\] notation. For example, the equation "x = 2" should be formatted as \\[x = 2\\].

    Return only the extracted content in Markdown format with embedded LaTeX for mathematical notation, without any additional text, explanations, or processing details. Ensure the output follows the logical flow of the entire page.
    """
        return prompt


