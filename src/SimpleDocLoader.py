# Simple RAG architecture demonstration
# Step 1 - Load document
# Step 2 - Split Document in Chunk
# Step 3 - Load chunks in vector DB using embeddings

# Sample code to invoke LLM and provide prompt and get answer
import os
import yaml
import logging
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# Load env variables
load_dotenv()

# Load base.yaml configuration
config_path = os.path.join("..", "configs", "base.yaml")
with open(config_path,"r") as file:
    config = yaml.safe_load(file)


# Retrieve data path
raw_data_dir = config.get("paths",{}).get("raw_data","")

log_dir = config.get("paths",{}).get("log_dir","")
os.makedirs(os.path.join("..",log_dir),exist_ok = True)
log_file = os.path.join("..",log_dir,"SimpleDocLoader.log")
logging.basicConfig(
    filename=log_file,
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

logging.info("Starting SimpleDocLoader.")
vector_dir = config.get("vector_store",{}).get("chroma",{}).get("persist_directory","")

# # Load PDF document
loader = PyPDFLoader(os.path.join("..",raw_data_dir,"HYD_Ticket.pdf"))
document = loader.load()

logging.info(f"Document Loaded. Total Pages: {len(document)}")
# print(f"Sample Content from page 1: {document[0].page_content[:200]}")

# Split document in chunks and load data in Chroma vector db using Hugging Face embeddings

# Access ingestion settings
ingestion_config = config.get("ingestion",{})
splitter_type = ingestion_config.get("splitter","RecursiveCharacterTextSplitter")
chunk_size = ingestion_config.get("chunk_size",100)
chunk_overlap = ingestion_config.get("chunk_overlap",10)

if splitter_type == "RecursiveCharacterTextSplitter":
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
else:
    raise ValueError("Unknown splitter type")

chunks = text_splitter.split_documents(document)

logging.info(f"Document Split into {len(chunks)} smaller chunks.")

# # Use Hugging Face local model for embeddings
model_name=config.get("embeddings",{}).get("model_name","HuggingFaceEmbeddings")
embeddings = HuggingFaceEmbeddings(model_name=model_name)

# # Save chunks into vector database
vector_db_type = config.get("vector_store",{}).get("backend","")

if vector_db_type == "chroma":
    persist_dir_str = config.get("vector_store",{}).get("chroma",{}).get("persist_directory","")
    if persist_dir_str != "":
        persist_dir = os.path.join("..",persist_dir_str)
else:
    raise ValueError("Unknown vector db type")

vector_db = Chroma.from_documents(documents=chunks, embedding=embeddings,persist_directory=persist_dir)
logging.info("Knowledge stored in Chroma.")