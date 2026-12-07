"""
This script handles the setup and execution of the web application.
"""
print("--- run.py started ---")
import os
from pathlib import Path
import shutil

from dotenv import load_dotenv

# Load environment variables
env_path = Path('.env')
env_example_path = Path('.env.example')

# If .env doesn't exist, create it from example
if not env_path.exists() and env_example_path.exists():
    shutil.copy(env_example_path, env_path)
    print("Created .env file from .env.example. Please update your API keys before proceeding.")

# Load environment vars
load_dotenv()
print("--- dotenv loaded ---")

# Check if at least one primary AI API key is set
if not os.getenv("OPENAI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
    print("WARNING: No primary AI API key (OPENAI_API_KEY or GOOGLE_API_KEY) found in environment variables.")
    print("Please set at least one API key in the .env file before running the application.")
    exit(1)

# Create necessary directories
os.makedirs("vector_db", exist_ok=True)
os.makedirs("learning_paths", exist_ok=True)
print("--- API key checked and dirs created ---")

# Import and run Flask app
import os
import sys

# Add the current directory to sys.path
sys.path.append(os.getcwd())

import web_app
print(f"DEBUG: web_app location: {web_app.__file__}")
print(f"DEBUG: sys.path: {sys.path}")

from web_app import create_app

app = create_app()
print("--- Flask app created via factory ---")

if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    # Disable debug mode to prevent auto-reloading issues
    debug = False
    
    print(f"Starting Adaptive Cognition Platform on port {port}")
    print("Visit http://localhost:5000 in your browser")
    
    app.run(host="0.0.0.0", port=port, debug=debug, use_reloader=False)
