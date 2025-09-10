# rag_pipeline.py

import os
from dotenv import load_dotenv

# Document Loaders
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader

# Text Splitters
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Vector Stores
from langchain_community.vectorstores import FAISS

# --- Use OpenAI for both Embeddings and Chat ---
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# Prompting
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

# --- CONFIGURATION ---
load_dotenv(override=True) # Load environment variables from .env file

# Define paths
UPLOAD_FOLDER = 'rag_files'
VECTOR_STORE_PATH = 'faiss_index'

# --- 1. FUNCTION TO PROCESS AND STORE VECTORS ---

def create_vector_store():
    """
    Processes all PDF files in the UPLOAD_FOLDER, splits them into chunks,
    creates embeddings using OpenAI, and stores them in a FAISS vector store.
    """
    print("Starting vector store creation...")
    
    loader = DirectoryLoader(UPLOAD_FOLDER, glob="*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()
    
    if not documents:
        print("No documents found to process.")
        return

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    
    if not chunks:
        print("Could not create chunks from the documents.")
        return

    print(f"Created {len(chunks)} chunks from {len(documents)} documents.")

    # Use OpenAIEmbeddings
    embeddings = OpenAIEmbeddings()

    # Create the FAISS vector store from the document chunks and embeddings
    vector_store = FAISS.from_documents(chunks, embeddings)

    # Save the vector store locally
    vector_store.save_local(VECTOR_STORE_PATH)
    
    print("Vector store created and saved at {VECTOR_STORE_PATH}")


# --- 2. FUNCTION TO CREATE A QA CHAIN FOR ANSWERING QUESTIONS ---

def create_qa_chain():
    """
    Loads the vector store and creates a question-answering chain
    that uses a retriever (with OpenAI embeddings) and an OpenAI LLM to generate answers.
    """
    print("Creating QA chain...")
    
    # Use OpenAIEmbeddings
    embeddings = OpenAIEmbeddings()

    if not os.path.exists(VECTOR_STORE_PATH):
        print("Vector store not found. Please upload documents first.")
        return None
        
    vector_store = FAISS.load_local(
        VECTOR_STORE_PATH, 
        embeddings, 
        allow_dangerous_deserialization=True
    )

    retriever = vector_store.as_retriever(search_kwargs={'k': 3})

    # --- CHANGE: Use ChatOpenAI for the final answer generation ---
    # The library will automatically use the OPENAI_API_KEY from your .env file
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)

    prompt_template = """
    You are a helpful assistant. Answer the question based only on the provided context.
    If the answer is not in the context, say "I don't know".

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
    
    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )
    
    print("QA chain created successfully.")
    return qa_chain