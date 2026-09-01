import logging
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import src.Utility as Utility
from threading import Event

class Ingestion:

    # def __init__(self, source_file:str, source_file_type:str):
    #     self.source_file = source_file
    #     self.source_file_type = source_file_type
    #     log_file = "Ingestion.log"
    #     Utility.set_logger(log_file)
    #     logging.info("Starting Ingestion module.")
    #     logging.info(f"Source file: {self.source_file}")
    #
    #     if source_file_type == "pdf":
    #         documentList = self.pdf_loader()
    #     else:
    #         raise ValueError("Unknown file source type")
    #     docChunks = self.splitter(documentList)
    #     self.vectorizer(docChunks)

    def __init__(self):
        pass

    def __call__(self, source_file:str, source_file_type:str, stop_event:Event = None):
        self.source_file = source_file
        self.source_file_type = source_file_type
        self.stop_event = stop_event
        self.logger = Utility.setup_logger("FileLoader.log")
        if self.stop_event.is_set():
            self.logger.info("Stopped before ingestion start")
            return
        self.logger.info("Starting Ingestion module.")
        self.logger.info(f"Source File: {self.source_file} and Source File Type: {self.source_file_type}")

        if source_file_type == "pdf":
            documentList = self.pdf_loader()
        elif source_file_type == "xlsx" or source_file_type == "xls":
            documentList = self.excel_loader()
        elif source_file_type == "txt" or source_file_type == "csv":
            documentList = self.txt_loader()
        else:
            self.logger.error("Unknown file source type")
            return
        docChunks = self.splitter(documentList)
        self.vectorizer(docChunks)

# =====================================================
# PDF loader function
# =====================================================
    def pdf_loader(self) -> list[Document] | None:
        if self.stop_event.is_set():
            self.logger.info("Stopped before pdf loader start")
            return
        data_dir = Utility.get_raw_data_directory()
        base_dir = Utility.get_base_dir()
        loader = PyPDFLoader(os.path.join(base_dir, data_dir, self.source_file))
        documentList = loader.load()
        self.logger.info(f"Document Loaded. Total Pages: {len(documentList)}")
        return documentList

    # =====================================================
    # Excel loader function
    # =====================================================
    def excel_loader(self) -> list[Document] | None:
        if self.stop_event.is_set():
            self.logger.info("Stopped before excel loader start")
            return
        try:
            import pandas as pd
            data_dir = Utility.get_raw_data_directory()
            base_dir = Utility.get_base_dir()
            file_path = os.path.join(base_dir, data_dir, self.source_file)
            df = pd.read_excel(file_path)
            documentList = [
                Document( page_content = row.to_string(),metadata = {"row_idx":idx})
                for idx, row in df.iterrows()
            ]
            self.logger.info(f"Document Loaded. Total Pages: {len(documentList)}")
            return documentList
        except Exception as e:
            self.logger.error(f"Error loading the excel file :{e}")
            return None

    # =====================================================
    # Text File loader function
    # =====================================================
    def txt_loader(self) -> list[Document] | None:
        if self.stop_event.is_set():
            self.logger.info("Stopped before txt loader start")
            return
        try:
            data_dir = Utility.get_raw_data_directory()
            base_dir = Utility.get_base_dir()
            file_path = os.path.join(base_dir, data_dir, self.source_file)
            with open(file_path, "r",encoding="utf-8") as f:
                content = f.read()

            documentList = [Document(page_content=content, metadata = {"file_name":self.source_file})]
            self.logger.info(f"Document Loaded. Total Pages: {len(documentList)}")
            return documentList
        except Exception as e:
            self.logger.error(f"Error loading the txt file :{e}")
            return None

# =====================================================
# Split document in to chunks based on chunk size defined in base.yaml
# =====================================================
    def splitter(self, documentList:list) -> list[Document] | None:
        if self.stop_event.is_set():
            self.logger.info("Stopped before splitter start")
            return
        splitter = Utility.get_splitter()
        chunk_size = Utility.get_chunk_size(splitter)
        chunk_overlap = Utility.get_chunk_overlap(splitter)
        # if new splitter added in base.yaml then add in below condition
        if splitter == "RecursiveCharacterTextSplitter":
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        else:
            self.logger.error("Unknown splitter type")
            return
        docChunks = text_splitter.split_documents(documentList)
        self.logger.info(f"Document Split into {len(docChunks)} smaller chunks.")
        return docChunks

# =====================================================
# Load chunks in vector db
# =====================================================
    def vectorizer(self, docChunks:list):
        global embeddings, model_name
        if self.stop_event.is_set():
            self.logger.info("Stopped before vector load start")
            return
        # =====================================================
        # Embedding Selection
        # =====================================================
        embedding_type = Utility.get_embedding_type()

        if embedding_type == "GoogleGenerativeAIEmbeddings":
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
            model_name = Utility.get_model_name(embedding_type)
            embeddings = GoogleGenerativeAIEmbeddings(
                model=model_name
            )
        elif embedding_type == "HuggingFaceEmbeddings":
            from langchain_huggingface import HuggingFaceEmbeddings
            model_name = Utility.get_model_name(embedding_type)
            embeddings = HuggingFaceEmbeddings(
                model_name=model_name
            )
        else:
            self.logger.error("Unknown embedding type provided.")

        self.logger.info(f"Embedding Type: {embedding_type} and Model Used: {model_name}")
        self.logger.info(f"Embeddings object type: {type(embeddings)}")

        vector_db_type = Utility.get_vector_db()
        persist_dir = Utility.get_vector_dir(vector_db_type)
        if vector_db_type == "chroma":
            from langchain_chroma import Chroma
            Chroma.from_documents(
                documents=docChunks,
                embedding=embeddings,
                collection_name=f"GENAI_{embedding_type}",
                persist_directory=persist_dir
            )
            self.logger.info("Knowledge stored in Chroma.")
        else:
            self.logger.error("Unknown vector db type")
            return
