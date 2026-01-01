import logging
import os
from langchain_classic.chains import RetrievalQA,ConversationalRetrievalChain
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
# from langchain_core.runnables.history import RunnableWithMessageHistory
# from langchain_community.chat_message_histories import ChatMessageHistory

import Utility

class Retriever:
    def __init__(self):
        log_file = "Retriever.log"
        Utility.set_logger(log_file)
        logging.info("Starting Retriever module.")
        print("Welcome to the Chatbot!")
        print("Type 'quit' to exit the chat.")
        rag_chain = self.set_rag_chain()
        while True:
            prompt = input("Enter your prompt: ")
            if prompt.lower() == 'quit':
                print("Thank you for using the Chatbot. Goodbye!")
                break
            response = rag_chain.invoke(prompt)
            print(f"\nR2D2 => ",response["result"])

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

        # set up vector store
        vectorstore = Chroma(
            collection_name="GENAI",
            embedding_function=embeddings,
            persist_directory=persist_dir
        )

        # Create a prompt template
        prompt_template = """Use the following pieces of context to answer the human's question. 
            If you don't know the answer, just say that you don't know, don't try to make up an answer.

        Context: {context}

        Human: {question}

        R2D2: """

        PROMPT = PromptTemplate(
            template=prompt_template, input_variables=["context", "question"]
        )


        rag_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vectorstore.as_retriever(),
            # prompt=PROMPT,
        )

        # rag_chain = ConversationalRetrievalChain.from_llm(
        #     llm=llm,
        #     retriever=vectorstore.as_retriever(),
        #     memory=memory,
        #     combine_docs_chain_kwargs={"prompt": PROMPT}
        # )
        return rag_chain

    # # Chatbot function
    # def chatbot(self,query):
    #     response = self.rag_chain({"question": query})
    #     return response['answer']
