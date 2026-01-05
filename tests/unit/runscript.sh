# command for fileLoaderAPI
uvicorn src.fileLoaderAPI:app --reload --port 9001

#command for chatAPI
uvicorn src.chatAPI:app --reload

#command for requirements.txt
pip install -r requirements.txt