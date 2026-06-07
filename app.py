import json
import os
import sys
import boto3
import streamlit as st
import numpy as np

# Used Titan embedding model for creating vectors 
from langchain_community.embeddings import BedrockEmbeddings
from langchain_community.llms import Bedrock 

# Data Ingestion
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_community.document_loaders import PyPDFDirectoryLoader

# Vector embeddings
from langchain_community.vectorstores import FAISS

# LLM models
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

# Bedrock clients
bedrock = boto3.client(service_name="bedrock-runtime", region_name="us-east-1")
bedrock_embeddings = BedrockEmbeddings(model_id="amazon.titan-embed-text-v1", client=bedrock)

# data ingestion
def data_ingestion():
    loader = PyPDFDirectoryLoader("Data")
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    docs = text_splitter.split_documents(documents)
    return docs

# vector embeddings and vector store
def get_vector_Store(docs):
    vectorstore_faiss = FAISS.from_documents(docs, bedrock_embeddings)
    vectorstore_faiss.save_local("faiss_index")
    
# LLM Model
def claude_LLM():
    llm = Bedrock(model_id="ai21.js-mid-v1", client=bedrock, model_karg={'maxTokens': 512})
    return llm

def Llama_LLM():
    llm = Bedrock(model_id="meta.llama2-70b-chat-v1", client=bedrock, model_karg={'max_gen_len': 512})
    return llm

# prompt template
prompt_template = """
Human: Use the following pieces of context to provide a concise answer to the question at the end but usse atleast summerize with 250 words with detailed explanation. dont try to make up the answer if you dont know
<context>{context}</context>
Question: {question}
assistant:"""

PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

def response_llm(llm, vextorstore_faiss, query):
    retriever = vextorstore_faiss.as_retriever(search_type="similarity", search_kwargs={"k": 3})
    document_chain = create_stuff_documents_chain(llm, PROMPT)
    rag_chain = create_retrieval_chain(retriever, document_chain)
    response = rag_chain.invoke({"input": query})
    return {
        "result": response["answer"],
        "source_documents": response.get("context", [])
    }

def main():
    st.set_page_config("Chat PDF")
    st.header("Chat with PDF using AWS Bedrock 💁")

    # This is the ONLY text_input that should exist in the entire file
    user_question = st.text_input("Ask a Question from the PDF Files")

    # Sidebar Menu
    with st.sidebar:
        st.title("Menu:")
        if st.button("Vectors Update"):
            with st.spinner("Processing..."):
                docs = data_ingestion()
                get_vector_Store(docs)
                st.success("Done")

    # Create two columns side-by-side INSIDE main()
    col1, col2 = st.columns(2)

    with col1:
        if st.button("Claude Output"):
            if not user_question:
                st.warning("Please ask a question first!")
            else:
                with st.spinner("Claude is thinking..."):
                    try:
                        faiss_index = FAISS.load_local(
                            "faiss_index", 
                            bedrock_embeddings, 
                            allow_dangerous_deserialization=True
                        )
                        llm = claude_LLM()
                        output = response_llm(llm, faiss_index, user_question)
                        
                        st.subheader("Claude Response:")
                        st.write(output["result"])
                        st.success("Done")
                    except Exception as e:
                        st.error(f"Error calling Claude: {str(e)}")

    with col2:
        if st.button("Llama 2 Output"):
            if not user_question:
                st.warning("Please ask a question first!")
            else:
                with st.spinner("Llama 2 is thinking..."):
                    try:
                        faiss_index = FAISS.load_local(
                            "faiss_index", 
                            bedrock_embeddings, 
                            allow_dangerous_deserialization=True
                        )
                        llm = Llama_LLM()
                        output = response_llm(llm, faiss_index, user_question)
                        
                        st.subheader("Llama 2 Response:")
                        st.write(output["result"])
                        st.success("Done")
                    except Exception as e:
                        st.error(f"Error calling Llama 2: {str(e)}")

# Make sure this is the absolute bottom of your file
if __name__ == "__main__":
    main()