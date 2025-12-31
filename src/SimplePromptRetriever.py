import os
import yaml

from dotenv import load_dotenv
from langchain_classic.chains import RetrievalQA
from langchain_ollama import ChatOllama

# Load env variables
load_dotenv()

# Load base.yaml configuration
config_path = os.path.join("..", "configs", "base.yaml")
with open(config_path,"r") as file:
    config = yaml.safe_load(file)

# Access LLM Model
API_PROVIDER = config.get("generation",{}).get("provider","")
if API_PROVIDER != "":
    API_MODEL = config.get("generation",{}).get("model_name","")
    temperature = config.get("generation",{}).get("temperature",0)
else:
    raise ValueError("Unknown API provider")


llm = ChatOllama(
    model=API_MODEL,
    temperature=temperature,
)

# connect database to Gemini
reg_chain = RetrievalQA.from_chain_type(llm = llm, chain_type = "stuff", retriever=vector_db.as_retriever())

prompt = input("Enter Your Prompt: ")

response = reg_chain.invoke(prompt)
print(response)