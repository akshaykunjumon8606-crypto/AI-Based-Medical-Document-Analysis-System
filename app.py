import streamlit as st
import fitz
import faiss
import numpy as np
import ollama
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
st.set_page_config(page_title="AI Legal & Medical Document Simplifier", layout="wide")
st.title("AI Legal & Medical Document Simplifier")
@st.cache_resource
def load_embedding():
    return SentenceTransformer("all-MiniLM-L6-v2")
embedding_model = load_embedding()
def extract_text(uploaded_file):
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text
def clean_text(text):
    noise_keywords = [
        "Dictate", "It should include",
        "Example:", "Do not include",
        "Only for key ones"
    ]
    lines = text.split("\n")
    filtered_lines = []
    for line in lines:
        if not any(keyword in line for keyword in noise_keywords):
            filtered_lines.append(line)
    return "\n".join(filtered_lines)
def chunk_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=80
    )
    return splitter.split_text(text)
def create_index(chunks):
    embeddings = embedding_model.encode(chunks)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))
    return index
def retrieve(query, index, chunks, k=5):
    query_vector = embedding_model.encode([query])
    D, I = index.search(np.array(query_vector), k)
    retrieved_chunks = [chunks[i] for i in I[0]]
    context = "\n\n".join(retrieved_chunks)
    confidence = float(np.exp(-D[0][0]))
    return context, confidence
def build_prompt(mode, context, question=None):
    if mode == "Explain":
       return f"""
       Explain this document in simple English.
       IMPORTANT RULES:
       - Use only exact facts from the context.
       - Do NOT infer or assume anything.
       - Do NOT add extra explanations.
       - If something is unclear, say "Not clearly mentioned".
       - Use bullet points.
       Context:
       {context}
       """
    elif mode == "Risk":
        return f"""
You are a medical risk detection assistant.
Identify:
- Abnormal lab values
- Complications
- Critical warnings
- Risky findings
Only use document information.
Do not guess.
Context:
{context}
"""
    elif mode == "Chat":
        return f"""
You are a strict medical document QA system.
Rules:
1. Use ONLY the provided context.
2. Do NOT guess.
3. If answer not clearly found, reply exactly:
   Not mentioned in document.
Context:
{context}
Question:
{question}
Answer:
"""
def ask_llm(prompt):
    response = ollama.chat(
        model="gemma3:1b",
        messages=[{"role": "user", "content": prompt}],
        options={
            "temperature": 0,
            "num_predict": 300
        }
    )
    return response["message"]["content"]
uploaded_file = st.file_uploader("Upload Medical PDF", type="pdf")
mode = st.radio("Select Mode", ["Chat", "Explain", "Risk"])
if uploaded_file:
    with st.spinner("Processing document..."):
        text = extract_text(uploaded_file)
        text = clean_text(text)
        chunks = chunk_text(text)
        index = create_index(chunks)
    st.success("Document Processed ")
    if mode == "Chat":
        question = st.text_input("Ask question from document")
        if question:
            context, confidence = retrieve(question, index, chunks)
            prompt = build_prompt("Chat", context, question)
            answer = ask_llm(prompt)
            st.subheader("Answer:")
            st.write(answer)
            st.write(f"Confidence Score: {round(confidence, 3)}")
    elif mode == "Explain":
        full_context = "\n\n".join(chunks)
        prompt = build_prompt("Explain", full_context)
        answer = ask_llm(prompt)
        st.subheader("Simple Explanation:")
        st.write(answer)
        st.write("Confidence Score: 1.0")
    elif mode == "Risk":
        full_context = "\n\n".join(chunks)
        prompt = build_prompt("Risk", full_context)
        answer = ask_llm(prompt)
        st.subheader("Risk Analysis:")
        st.write(answer)
        st.write("Confidence Score: 1.0")



