# Use an official Python runtime as a parent image
FROM python:3.12-slim

# Set environment variables for Poetry
ENV POETRY_VERSION=1.4.0

# Install system dependencies including distutils, pip, and setuptools
RUN apt-get update && apt-get install -y \
    curl \
    build-essential \
    python3-distutils \
    python3-setuptools \
    python3-pip \
    python3-apt \
    && apt-get clean

# Install Poetry
RUN curl -sSL https://install.python-poetry.org | python3 - \
    && ln -s /root/.local/bin/poetry /usr/local/bin/poetry

# Set the working directory inside the container
WORKDIR /app

# Copy the pyproject.toml and poetry.lock to leverage Docker caching for dependencies
COPY pyproject.toml poetry.lock ./

# Install project dependencies using Poetry (without disabling the virtual environment)
RUN poetry install --no-interaction --no-ansi

# Copy the rest of the application code to the container
COPY . .

# Expose the FastAPI port from settings (defined at runtime)
EXPOSE 8000

# Start the FastAPI app with Uvicorn using the dynamically set port
CMD ["poetry", "run", "uvicorn", "files_service.main:app", "--host", "0.0.0.0", "--port", "8000"]
