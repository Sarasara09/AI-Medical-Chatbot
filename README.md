# AI Medical Chatbot

AI Medical Chatbot is an AI-powered medical chatbot that answers questions based on your medical PDF documents. Built with LangChain, HuggingFace embeddings, FAISS vector search, and Streamlit for a clean chat interface.

## Features

- Load and chunk medical PDFs automatically  
- Create vector embeddings with HuggingFace's `all-MiniLM-L6-v2`  
- Search documents efficiently using FAISS  
- Use Groq-hosted LLM for fast, contextual answers  
- Interactive chat UI with Streamlit, maintaining conversation context

## Usage
Upload your medical PDFs and build the vector database
Ask questions in natural language through the chat interface
Receive answers strictly based on your documents’ content

## Notes
The chatbot won’t guess or make up answers outside your documents
Performance depends on document size and Groq API limits

## License
MIT License
