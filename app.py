import os
import streamlit as st
from pypdf import PdfReader
from openai import OpenAI
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="PDF Knowledge Assistant", page_icon="📚")
st.title("📚 PDF Knowledge Assistant")
st.write("Ask questions about an uploaded PDF. The app retrieves relevant passages and uses an LLM to answer.")

api_key = st.sidebar.text_input("OpenAI API key", type="password")
uploaded = st.file_uploader("Upload a PDF", type=["pdf"])

def extract_chunks(file):
    reader = PdfReader(file)
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    words = text.split()
    chunk_size, overlap = 180, 35
    chunks = []
    for start in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[start:start + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks

if uploaded:
    chunks = extract_chunks(uploaded)
    if not chunks:
        st.error("No readable text was found. If this is a scanned PDF, run OCR first.")
        st.stop()

    st.success(f"Loaded {len(chunks)} text chunks from {uploaded.name}.")
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(chunks)

    question = st.text_input("Ask a question about this PDF")
    if question:
        query_vector = vectorizer.transform([question])
        scores = cosine_similarity(query_vector, matrix).flatten()
        best_ids = np.argsort(scores)[::-1][:3]
        context = "\n\n".join(chunks[i] for i in best_ids if scores[i] > 0)

        if not context:
            st.warning("I couldn't find a relevant passage in this document. Try rephrasing your question.")
        elif not api_key:
            st.info("Relevant passages retrieved. Add an OpenAI API key in the sidebar to generate an LLM answer.")
            with st.expander("Retrieved document passages"):
                st.write(context)
        else:
            try:
                client = OpenAI(api_key=api_key)
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": "Answer only using the supplied document context. If the answer is not present, say so. Be concise."},
                        {"role": "user", "content": f"Document context:\n{context}\n\nQuestion: {question}"}
                    ],
                    temperature=0.2
                )
                st.subheader("Answer")
                st.write(response.choices[0].message.content)
                with st.expander("Sources retrieved from the PDF"):
                    for i in best_ids:
                        if scores[i] > 0:
                            st.write(f"Passage {i+1} (similarity score: {scores[i]:.2f})")
                            st.write(chunks[i])
            except Exception as e:
                st.error(f"LLM request failed: {e}")
else:
    st.info("Upload a PDF to begin.")
