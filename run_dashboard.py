"""Entrypoint launcher for FerryCast-AI Streamlit app."""

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    home_path = Path(__file__).resolve().parent / "app" / "Home.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(home_path)], check=True)
