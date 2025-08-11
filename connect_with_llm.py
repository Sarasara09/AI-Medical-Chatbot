import os
import langchain_groq
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


from dotenv import load_dotenv
import os

load_dotenv()  
GROQ_API_KEY = os.environ.get("GROQ_API_KEY") 


def load_llm():
    return ChatGroq(
        groq_api_key=GROQ_API_KEY,      
        model_name="meta-llama/llama-4-maverick-17b-128e-instruct", 
        temperature=0.5
    )


CUSTOM_PROMPT_TEMPLATE = """
Use the pieces of information provided in the context to answer user's question.
If you don't know the answer, just say you don't know—don't try to make one up.
Only answer using the provided context.

Context: {context}
Question: {question}

Answer:
"""

def set_custom_prompt(template_str):
    return PromptTemplate(template=template_str, input_variables=["context", "question"])

DB_FAISS_PATH = "vectorstore/db_faiss"

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)


qa_chain = RetrievalQA.from_chain_type(
    llm=load_llm(),
    chain_type="stuff",
    retriever=db.as_retriever(search_kwargs={'k': 3}),
    return_source_documents=True,
    chain_type_kwargs={'prompt': set_custom_prompt(CUSTOM_PROMPT_TEMPLATE)}
)


user_query = input("Write your query: ")
response = qa_chain.invoke({'query': user_query})

print("\nRESULT:", response["result"])
print("\nSOURCE DOCUMENTS:", response["source_documents"])
