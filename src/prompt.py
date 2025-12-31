import os
from langchain_ollama import ChatOllama
from dotenv import load_dotenv

load_dotenv()

#API_KEY = os.getenv("API_KEY","")
API_MODEL = os.getenv("OLLAMA_API_MODEL","")

llm = ChatOllama(
    model=API_MODEL,
    temperature=.4,
)

message_history = []

prompt = input("Enter Your Prompt: ")
message_history = message_history.append(prompt)

try:
    response = llm.invoke(prompt)
    print("R2D2 :: ",response.content)
except Exception as e:
    error_code = getattr(e, "code", "UNKNOWN")
    error_message = str(e)
    print(f"Error Occurred: {error_code} - {error_message}")
