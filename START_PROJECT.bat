@echo off
python -m pip install -r requirements.txt
start "" "http://127.0.0.1:8000"
python -m uvicorn main:app --host 0.0.0.0 --reload
pause
