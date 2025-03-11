import subprocess
import sys

def run_with_poetry():
    """Run the FastAPI app and the folder watcher using Poetry."""
    
    cmd = ["poetry", "run", "python", "-m", "knowledge_graph_service"]
    print(f"Re-running with Poetry: {cmd}")
    result = subprocess.run(cmd)
    sys.exit(result.returncode)

if __name__ == "__main__":
    run_with_poetry()