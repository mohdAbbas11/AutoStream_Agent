import os
import sys
import uuid
from dotenv import load_dotenv

def main():
    load_dotenv()
    
    openai_key = os.environ.get("OPENAI_API_KEY")
    hf_key = os.environ.get("HF_TOKEN")
    
    if not ((openai_key and openai_key.startswith("sk-")) or (hf_key and hf_key.startswith("hf_"))):
        print("\nError: No valid API key found in .env")
        print("Please set either OPENAI_API_KEY (for GPT-4o-mini) or HF_TOKEN (for Hugging Face).\n")
        sys.exit(1)
        
    print("Initializing agent...")
    
    try:
        from agent import run_agent
    except Exception as e:
        print(f"Failed to initialize agent: {e}")
        sys.exit(1)
    
    print("\nStarting AutoStream AI Web Interface...")
    
    import subprocess
    server_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "server.py")
    
    try:
        subprocess.run([sys.executable, server_script])
    except KeyboardInterrupt:
        print("\nServer stopped.")

if __name__ == "__main__":
    main()
