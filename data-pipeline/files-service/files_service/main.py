from fastapi import FastAPI, UploadFile, Form
import os
import shutil
from files_service.md_file import MDFile
from shared_service.rabbitmq_client import RabbitMQConnection
from shared_service.config import shared_settings as settings
from shared_service.file_type_map import FileTypeMap
import uvicorn

app = FastAPI()
file_map = FileTypeMap()

@app.post("/upload/")
async def upload_pdf(course: str = Form(...), type: str = Form(...), file: UploadFile = Form(...)):
    """Endpoint to upload PDF and send the extracted text to RabbitMQ."""
    try:
        # Validate the type
        if file_map.is_valid_type(type) is False:
            return {"status": "error", "message": "Invalid file type"}
        
        contents: bytearray = await file.read()

        # Extract text from the PDF
        extracted_text = ""
        try:
            file = MDFile(file_contents=contents, course_name=course, file_type=type)
            extracted_text = file.extract_text()
        except Exception as e:
            return {"status": "error", "message": f"Error processing file: {str(e)}"}
        
        if extracted_text == "":
            return {"status": "error", "message": "Error extracting text from file"}
        
        # Send text to RabbitMQ
        publish_to_rabbitmq(type, extracted_text)

        return {"status": "success", "message": "Text extracted and sent to RabbitMQ"}

    except Exception as e:
        return {"status": "error", "message": f"An error occurred: {str(e)}"}

def publish_to_rabbitmq(queue_name: str, data: str):
    """Publish data to a RabbitMQ queue."""
    rabbitmq_conn = RabbitMQConnection()
    rabbitmq_conn.publish_message(data, queue_name)

def main():
    """Entry point for running the FastAPI app."""
    uvicorn.run("files_service.main:app", host="0.0.0.0", port=settings.fastapi_port, reload=True)