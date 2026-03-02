######RAG APPLICATION######
from app import jina_api_key
import streamlit as st
from dotenv import load_dotenv
import os

load_dotenv()
apikey = os.getenv('JINA_API_KEY')

#1. Data Ingestion
from pypdf import PdfReader
from io import BytesIO

def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        # Case 1:Streamlit's UploadedFile
        if hasattr(pdf,'read'):
            pdf_bytes = pdf.read()
        # Case 2: raw bytes already
        elif isinstance(pdf,bytes):
            pdf_bytes = pdf
        else:
            raise ValueError('Unsupported PDF input type')

        # Wrap into BytesIO so pypdf can seek
        pdf_file = BytesIO(pdf_bytes)

        try:
            pdf_reader = PdfReader(pdf_file)
            for page in pdf_reader.pages:
                text += page.extract_text() or ""
        except Exception as e:
            print(f"❌ Failed to read PDF: {e}")
    return text

#2. Text splitting
from langchain.text_splitter import RecursiveCharacterTextSplitter

def get_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 100
    )
    chunks = text_splitter.split_text(text)
    return chunks

#3. Embeddings and Vectoretores
from langchain.community.embeddings import JinaEmbeddings
from langchain.vectorestores import FAISS

def get_vectorestore(chunks):
    embeddings = JinaEmbeddings(model_name='jina-embeddings-v4',jina_api_key=jina_api_key)

    