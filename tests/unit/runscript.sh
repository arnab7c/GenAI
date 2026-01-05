# command for fileLoaderAPI
uvicorn src.fileLoaderAPI:app --reload --port 9001

#command for chatAPI
uvicorn src.chatAPI:app --reload

#command for requirements.txt
pip install -r requirements.txt

# test RAG chain from backend
curl -X POST -F "prompt=hello" http://127.0.0.1:8000/ask