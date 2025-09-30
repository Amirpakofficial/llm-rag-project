set -e
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python src/ingest.py
uvicorn src.query_app:app --host 0.0.0.0 --port 8000