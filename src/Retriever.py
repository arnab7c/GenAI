import logging
import os
from langchain_classic.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_chroma import Chroma

import Utility

class Retriever:
    def __init__(self):
        log_file = "Retriever.log"
        Utility.set_logger(log_file)
        logging.info("Starting Retriever module.")
        rag_chain = self.set_rag_chain()
        prompt = input("Enter your prompt: ")
        response = rag_chain.invoke(prompt)
        print("R2D2 => ",response["result"])

    def set_llm(self):
        llm_provider = Utility.get_llm_provider()
        llm_model = Utility.get_llm_model(llm_provider)
        temperature = Utility.get_temperature(llm_provider)

        llm = ChatOllama(
            model=llm_model,
            temperature=temperature,
        )
        return llm

    def set_rag_chain(self):
        llm = self.set_llm()
        embedding = Utility.get_embedding_type()
        model_name = Utility.get_model_name(embedding)
        embeddings = HuggingFaceEmbeddings(model_name=model_name)
        vector_db_type = Utility.get_vector_db()
        persist_dir = Utility.get_vector_dir(vector_db_type)

        vectorstore = Chroma(
            collection_name="GENAI",
            embedding_function=embeddings,
            persist_directory=persist_dir
        )
        rag_chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=vectorstore.as_retriever())
        return rag_chain

