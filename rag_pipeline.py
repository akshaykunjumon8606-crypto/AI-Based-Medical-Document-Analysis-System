
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import ollama
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
def chunk_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    return splitter.split_text(text)
def create_embeddings(chunks):
    return embedding_model.encode(chunks)
def create_faiss_index(embeddings):
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))
    return index
def retrieve(query, index, chunks, k=3):
    query_vector = embedding_model.encode([query])
    D, I = index.search(np.array(query_vector), k)
    retrieved_chunks = [chunks[i] for i in I[0]]
    confidence = 1 / (1 + D[0][0])
    return retrieved_chunks, confidence
def build_prompt(mode, context, question=None):
    if mode == "Explain":
        return f"""
        Explain this document in very simple English.
        Assume the reader is 10 years old.
        Use bullet points.
        Highlight risky parts clearly.
        Context:
        {context}
        """
    elif mode == "Risk":
        return f"""
        Identify risky clauses, hidden penalties,
        termination conditions or unclear wording.
        Explain why they are risky.
        Context:
        {context}
        """
    elif mode == "Chat":
        return f"""
        Use only the context below.
        If answer not found say 'Not mentioned in document'.
        Do not guess.
        Context:
        {context}
        Question:
        {question}
        """
def ask_llm(prompt):
    response = ollama.chat(
        model="gemma3:1b",
        messages=[{"role": "user", "content": prompt}]
    )
    return response["message"]["content"]
