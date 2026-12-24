@echo off
cd /d "%~dp0"
echo Starting Crop & Leaf Disease Identifier Backend + Web UI...
echo Open http://127.0.0.1:8000 in your browser (Swagger docs: http://127.0.0.1:8000/docs)
start "" http://127.0.0.1:8000
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
pause
