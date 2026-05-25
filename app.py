# Import Streamlit
# Streamlit helps us create a web UI very easily using Python
# We use it for chatbot interface, input box, displaying answers, etc.
import streamlit as st


# Import Chroma vector database
# Chroma stores embeddings (vectors) of PDF chunks
# Later retriever searches relevant chunks from this database
from langchain_community.vectorstores import Chroma


# Import HuggingFace embedding model
# Embeddings convert text into numerical vectors
# AI uses vectors for semantic similarity search
from langchain_huggingface import HuggingFaceEmbeddings


# Import Ollama LLM
# Ollama helps us run local AI models like llama3 locally
# without OpenAI API
from langchain_ollama import OllamaLLM


# Configure Streamlit page settings

# page_title
# → Browser tab title

# page_icon
# → Emoji icon in browser tab

# layout="centered"
# → Keeps content in center for cleaner UI
st.set_page_config(
    page_title="Local RAG Assistant",
    page_icon="📚",
    layout="centered"
)


# Main heading shown in UI
st.title("📚 Local RAG Assistant")


# Small description below title
st.markdown("Ask questions from your uploaded PDF document")


# Horizontal line separator in UI
# improves UI readability
st.divider()


# Load embedding model

# all-MiniLM-L6-v2:
# lightweight sentence transformer model

# Why we use this?
# → Fast
# → Good semantic understanding
# → Low RAM usage
# → Best for local projects

# This converts PDF chunks into vectors
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Load existing Chroma vector database

# persist_directory="chroma_db"
# → reads stored embeddings from chroma_db folder

# embedding_function=embeddings
# → tells Chroma which embedding model was used
vector_db = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)


# Create retriever object

# Retriever searches most relevant chunks
# from vector database based on user question

# search_kwargs={"k": 3}
# → retrieve top 3 relevant chunks

# Why not large number?
# → Too many chunks confuse LLM
# → Slower response
# → More RAM usage

# Why 3?
# → Good balance between accuracy and speed
retriever = vector_db.as_retriever(search_kwargs={"k": 3})


# Load local LLM using Ollama

# model="llama3.2:1b"
# → lightweight local model

# Why this model?
# → Your laptop RAM is low
# → Smaller model runs smoothly
# → Faster responses

# Bigger models need more RAM
llm = OllamaLLM(model="llama3.2:1b")


# Create text input box in Streamlit UI

# User types question here

# placeholder
# → example shown before typing
question = st.text_input(
    "Enter your question:",
    placeholder="Example: What are Pradeep's technical skills?"
)


# Check if user entered any question

# if no input → nothing happens
# if input exists → generate answer
if question:


    # Show loading spinner while AI processes answer

    # Improves user experience
    with st.spinner("Generating answer..."):


        # Search relevant chunks from vector database

        # retriever.invoke(question)
        # → finds semantically relevant PDF chunks

        docs = retriever.invoke(question)


        # Combine all retrieved chunks into one context string

        # doc.page_content
        # → actual text inside retrieved chunk

        # "\n\n"
        # → adds spacing between chunks
        context = "\n\n".join([doc.page_content for doc in docs])


        # Create final prompt for LLM

        # Prompt Engineering:
        # We instruct AI how to behave

        # Why this prompt?
        # → Restricts hallucination
        # → Forces AI to answer only from PDF
        # → Gives professional response

        prompt = f"""
You are a helpful AI assistant.

Answer the user's question ONLY using the provided PDF context.

If answer is unavailable, say:
'I could not find the answer in the uploaded PDF.'

Context:
{context}

Question:
{question}

Answer:
"""


        # Send prompt to local LLM

        # llm.invoke()
        # → generates final AI response
        response = llm.invoke(prompt)


    # Success message after answer generation
    st.success("Answer Generated Successfully")


    # Small heading before answer
    st.subheader("Answer")


    # Display final AI response on UI
    st.write(response)


# Another horizontal divider
st.divider()


# Footer text at bottom of app
# shows technologies used in project
st.caption("Built using LangChain, Ollama, ChromaDB, and Streamlit")