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
    retriver=db.as_retriver(search_kwargs={'k':3})

    generator = pipeline("text2text-generation", model="google/flan-t5-base", device=-1)
    llm = HuggingFacePipeline(pipeline=generator)

    chatbot = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever
    )

    st.success("✅ PDF uploaded and processed!")

    # --- Chat Interface ---
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    user_input = st.text_input("Ask a question about the PDF:")

    if user_input:
        response = chatbot({"question": user_input, "chat_history": st.session_state.chat_history})
        st.session_state.chat_history.append((user_input, response["answer"]))

    # Display chat
    for q, a in st.session_state.chat_history:
        st.markdown(f"**You:** {q}")
        st.markdown(f"**Bot:** {a}")
