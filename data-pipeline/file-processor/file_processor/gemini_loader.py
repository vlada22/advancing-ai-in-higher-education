import google
import google.generativeai as genai
import pathlib
import time
import logging
import fitz
import os
from typing import List, Dict, Generator
import shutil

logger = logging.getLogger(__name__)

class GeminiLoader:
    def __init__(self, llm_model: str):
        self._llm = genai.GenerativeModel(llm_model)

    def process_course(self, course_name: str, folder_path: str, output_dir: str, chunk_size: int = 10) -> None:
        source_folder = os.path.join(folder_path, course_name)
        destination_folder = os.path.join(output_dir, course_name)

        os.makedirs(destination_folder, exist_ok=True)

        for file in os.listdir(source_folder):
            if file.endswith(".pdf"):
                pdf_path = os.path.join(source_folder, file)
                base_name = file.replace(".pdf", "")
                md_path = os.path.join(destination_folder, f"{base_name}.md")

                if os.path.exists(md_path):
                    logger.info(f"Skipping PDF: {pdf_path}. Markdown file already exists: {md_path}")
                    continue

                pdf_chunks = self.split_pdf(pdf_path, chunk_size, os.path.join(source_folder, "chunks"))
                
                self.process_pdf_chunks(pdf_chunks, md_path)

    def process_pdf_chunks(self, pdf_chunks: List[str], output_md_path: str) -> None:
        with open(output_md_path, "w", encoding="utf-8") as f:
            for pdf_chunk in pdf_chunks:
                logger.info(f"Processing PDF chunk: {pdf_chunk}")
                sample_pdf = genai.upload_file(pdf_chunk)

                response = self._llm.generate_content(
                        [
                            self.__get_prompt(),
                            sample_pdf
                        ],
                        generation_config=genai.types.GenerationConfig(
                        max_output_tokens=8192,
                        temperature=1,
                        top_p=0.95,
                        stop_sequences=["___END_OF_PAGE___"],
                        ),
                        stream=True
                    )
                
                for chunk in response:
                    try:
                        #logger.info(f"file: {pdf_chunk} - gemini response: {chunk}")
                        f.write(chunk.text)
                    except:
                        logger.error(f"Error processing PDF chunk: {pdf_chunk}, response: {chunk}")

    def split_pdf(self, pdf_path: str, chunk_size: int, output_dir: str) -> List[str]:
        logger.info(f"Splitting PDF: {pdf_path}")
        pdf = fitz.open(pdf_path)
        base_name = os.path.basename(pdf_path).replace(".pdf", "")

        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
        os.makedirs(output_dir, exist_ok=True)

        results = []

        for i in range(0, pdf.page_count, chunk_size):
            chunk_pdf = fitz.open()  # Create a new PDF for each chunk
            for j in range(i, min(i + chunk_size, pdf.page_count)):
                chunk_pdf.insert_pdf(pdf, from_page=j, to_page=j)

            output_path = os.path.join(output_dir, f"{base_name}_{i // chunk_size + 1}.pdf")
            chunk_pdf.save(output_path)
            chunk_pdf.close()
            #logger.info(f"Split PDF: {output_path}")

            results.append(output_path)

        pdf.close()

        return results

    @staticmethod
    def __get_prompt() -> str:
        prompt = """
I have uploaded a PDF file. This pdf file contains learning materials from a university course. Please process each page as follows:

1. Extract all text found on each page, including titles, descriptions, labels, or body text.
2. If a page contains a chart, graph, or other visual data representation, provide a concise text summary of the key information based on any text, labels, or data points visible within the visual. Describe the visual content in words only. **Do not embed images or use base64-encoded images**. If text labels or data points within the visual are not readable, describe the general type of visual (e.g., "Bar chart with labeled axes") and any recognizable elements.
3. For any mathematical expressions or formulas detected, use LaTeX formatting in display mode with \\[ ... \\] notation. For example, the equation "x = 2" should be formatted as \\[x = 2\\].
4. If there are any tables or lists, extract the content in a structured format, such as a bulleted list or table format.
5. If there are any code snippets or programming examples, mark them as code blocks using triple backticks (```) and specify the programming language if it is identifiable.
Please apply any other relevant formatting or structure to the extracted content that is recommended for educational materials, but do not include anything additional beyond the extracted content itself.

Return only the extracted content in Markdown format with embedded LaTeX for mathematical notation, without any additional text, explanations, or processing details. Ensure the output follows the logical flow of the entire page.
"""
        return prompt
