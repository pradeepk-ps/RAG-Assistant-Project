# Import PyPDFLoader
# This helps us read and extract text from PDF files
from langchain_community.document_loaders import PyPDFLoader

# Import RecursiveCharacterTextSplitter
# This splits large PDF text into smaller chunks
# because LLMs cannot process huge text at once
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Import Chroma vector database
# Chroma stores embeddings (vectors) for semantic search
from langchain_community.vectorstores import Chroma

# Import HuggingFace embedding model
# Embeddings convert text into numerical vectors
# so AI can understand semantic meaning
from langchain_huggingface import HuggingFaceEmbeddings


# Print message in terminal
# just to know current execution step
print("Loading PDF...")


# Create PDF loader object
# It points to our PDF file inside data folder
loader = PyPDFLoader("data/sample.pdf")

# Load and extract text from PDF
# This returns document objects containing page content
documents = loader.load()


# Print current process
print("Splitting document into chunks...")


# Create text splitter object
# chunk_size=500 means:
# each text chunk contains around 500 characters

# chunk_overlap=50 means:
# 50 characters repeated between chunks
# to maintain context continuity
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

# Split the full PDF text into smaller chunks
chunks = splitter.split_documents(documents)


# Print total number of chunks created
print(f"Total chunks created: {len(chunks)}")


# Print current process
print("Creating embeddings...")


# Load HuggingFace embedding model
# This model converts text chunks into vectors
# all-MiniLM-L6-v2 is lightweight and fast
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Print current process
print("Storing vectors into ChromaDB...")


# Create Chroma vector database
# Store all chunk embeddings inside chroma_db folder

# documents=chunks
# → stores chunked text

# embedding=embeddings
# → converts chunks into vectors

# persist_directory="chroma_db"
# → saves vector database locally
vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="chroma_db"
)


# Final success message
print("Vector database created successfully!")