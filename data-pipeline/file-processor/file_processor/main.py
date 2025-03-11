import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()],
)

import os

import google.generativeai as genai
from file_processor.gemini_loader import GeminiLoader

logger = logging.getLogger(__name__)

def main():

    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

    courses = ["operating_systems", "web_design", "data_science", "integrated_systems"]
    courses_overview = ["operating_systems_overview", "web_design_overview", "data_science_overview", "integrated_systems_overview"]
    loader = GeminiLoader(llm_model="gemini-1.5-flash")

    for course in courses:
        loader.process_course(course, "./data_materials", "./data", chunk_size=10)

    for course in courses_overview:
        loader.process_course(course, "./data_materials", "./data", chunk_size=10)