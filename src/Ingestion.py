import logging
import os

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import Utility


class Ingestion:

    def __init__(self, source_file:str, source_file_type:str):
        self.source_file = source_file
        self.source_file_type = source_file_type
        log_file = "Ingestion.log"
        Utility.set_logger(log_file)
        logging.info("Starting Ingestion module.")
        logging.info(f"Source file: {self.source_file}")

        if source_file_type == "PDF":
            documentList = self.pdf_loader()
        else:
            raise ValueError("Unknown file source type")
        docChunks = self.splitter(documentList)
        self.vectorizer(docChunks)

    def pdf_loader(self) -> list:
        data_dir = Utility.get_raw_data_directory()
        base_dir = Utility.get_base_dir()
        loader = PyPDFLoader(os.path.join(base_dir, data_dir, self.source_file))
        documentList = loader.load()
        logging.info(f"Document Loaded. Total Pages: {len(documentList)}")
        return documentList

    def splitter(self, documentList:list) -> list:
        splitter = Utility.get_splitter()
        chunk_size = Utility.get_chunk_size(splitter)
        chunk_overlap = Utility.get_chunk_overlap(splitter)
        # if new splitter added in base.yaml then add in below condition
        if splitter == "RecursiveCharacterTextSplitter":
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        else:
            raise ValueError("Unknown splitter type")
        docChunks = text_splitter.split_documents(documentList)
        logging.info(f"Document Split into {len(docChunks)} smaller chunks.")
        return docChunks

    def vectorizer(self, docChunks:list):
        embedding = Utility.get_embedding_type()
        model_name = Utility.get_model_name(embedding)
        embeddings = HuggingFaceEmbeddings(model_name=model_name)
        vector_db_type = Utility.get_vector_db()
        persist_dir = Utility.get_vector_dir(vector_db_type)
        if vector_db_type == "chroma":
            Chroma.from_documents(documents=docChunks, embedding=embeddings,
                                  collection_name="GENAI",persist_directory=persist_dir)
            logging.info("Knowledge stored in Chroma.")
        else:
            raise ValueError("Unknown vector db type")
