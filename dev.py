import streamlit as st
from dotenv import load_dotenv
import os

load_dotenv()
jina_api_key = os.getenv('JINA_API_KEY')

# 1. Data ingestion
from pypdf import PdfReader
from io import BytesIO

def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        # Case 1: Streamlit's UploadedFile
        if hasattr(pdf, "read"):
            pdf_bytes = pdf.read()
        # Case 2: raw bytes already
        elif isinstance(pdf, bytes):
            pdf_bytes = pdf
        else:
            raise ValueError("Unsupported PDF input type")

        # Wrap into BytesIO so pypdf can seek()
        pdf_file = BytesIO(pdf_bytes)

        try:
            pdf_reader = PdfReader(pdf_file)
            for page in pdf_reader.pages:
                text += page.extract_text() or ""
        except Exception as e:
            print(f"❌ Failed to read PDF: {e}")
    return text

from langchain.text_splitter import RecursiveCharacterTextSplitter

def get_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000, chunk_overlap=100
    )
    chunks = text_splitter.split_text(text)
    return chunks

from langchain_community.embeddings import JinaEmbeddings
from langchain.vectorstores import FAISS

def get_vectorestore(chunks):
    #embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001") 
    embeddings = JinaEmbeddings(model_name="jina-embeddings-v4",jina_api_key=jina_api_key)
    vectorestore = FAISS.from_texts(chunks,embedding=embeddings)
    vectorestore.save_local("Faiss.index")


def get_vectorestore(chunks):
    embeddings = JinaEmbeddings(model_name="jina-embeddings-v4", jina_api_key=jina_api_key)
    # Create FAISS index from embeddings and corresponding texts
    vectorestore = FAISS.from_embeddings(chunks,embeddings)
    return vectorestore

# 4. Prompting,Model,Chain
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.question_answering import load_qa_chain

def get_convesation():
    template = """You should answer the questions according to the context provided.
    Generate all the appropriate answers by fetching all the details related to the questions 
    from the context provided.
    
    context{context}
    question{question}

    Answer:
    """
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=template
    )
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.4)
    chain = load_qa_chain(model, chain_type="stuff", prompt=prompt)

    return chain

# 5. User Input,chain,Retrieval
def user_input(user_question):
    #embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    embeddings = JinaEmbeddings(model_name="jina-embeddings-v4",jina_api_key=api_key)
    db = FAISS.load_local("Faiss.index",embeddings,allow_dangerous_deserialization=True)
    docs = db.similarity_search(user_question)

    chain = get_convesation()

    response = chain.invoke(
        {"input_documents":docs, "question":user_question},
        #return_only_output = True

    )
    print(response)
    st.write("Reply :",response["output_text"])


def main():
    st.set_page_config(page_title="pdfGPT",page_icon=":books:")
    st.header("pdfGPT:books:")
    user_question = st.text_input("Ask your pdfs")

    if user_question:
        user_input(user_question)
    

    with st.sidebar:
        st.title("Menu:")
        pdf_docs = st.file_uploader("First Upload your documents here",accept_multiple_files=True, type=["pdf"])

        if st.button("Submit & Process"):
                with st.spinner("processing..."):
                    raw_text = get_pdf_text(pdf_docs)
                    text_chunks = get_chunks(raw_text)
                    get_vectorestore(text_chunks)
                    st.success("Done")




if __name__=="__main__":
    main()