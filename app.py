import os
import streamlit as st
import tempfile
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import HuggingFacePipeline
from langchain.chains import ConversationalRetrievalChain


st.set_page_config(page_title="📄 AI Document Chatbot", layout="wide")

st.title("📄 AI Document Search Chatbot")
st.write("Upload a PDF and ask questions about it!")

# --- File Upload ---
uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False,suffix='pdf') as tmp:
        tmp.write(uploaded_file.read())
        path=tmp.name

    loader=PyPDFLoader(path)
    docs=loader.load()
    spliter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=100)
    splited_doc=spliter.split_documents(docs)
    print(docs)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.from_documents(chunks, embeddings)
