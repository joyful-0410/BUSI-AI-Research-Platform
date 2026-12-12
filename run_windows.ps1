$ErrorActionPreference = 'Stop'
# Run this script from the project root after activating the project's Python environment.
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8002
