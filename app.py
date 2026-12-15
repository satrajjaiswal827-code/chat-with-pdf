# ==== PART 1: Bring in the tools we need ====
import numpy as np
import streamlit as st
from google import genai
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import time

MODEL = "gemini-3.6-flash"  # cheap and fast. 
CHUNK_SIZE = 800             # how many characters in one piece
CHUNK_OVERLAP = 150          # pieces overlap a little so no sentence is cut badly
TOP_K = 3                    # how many best pieces we send to the LLM

st.set_page_config(page_title="Chat with your PDF")


# ==== PART 2: Load the "meaning to numbers" model (only once) ====
@st.cache_resource
def load_embedder():
    # Free model that runs on your own laptop. First run downloads it once.
    return SentenceTransformer("all-MiniLM-L6-v2")


# ==== PART 3: STEP 1 - Read the PDF ====
def read_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


# ==== PART 4: STEP 2 - Cut the text into small pieces (chunks) ====
def split_into_chunks(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        piece = text[start:start + size].strip()
        if piece:
            chunks.append(piece)
        start += size - overlap
    return chunks


# ==== PART 5: STEPS 3 and 4 - Turn text into numbers, find the best pieces ====
def find_best_chunks(question, chunks, chunk_vectors, embedder, top_k=TOP_K):
    question_vector = embedder.encode([question], normalize_embeddings=True)[0]
    scores = chunk_vectors @ question_vector      # bigger score = closer meaning
    best_positions = np.argsort(scores)[::-1][:top_k]
    return [chunks[i] for i in best_positions]


# ==== PART 6: STEP 5 - Ask the LLM, using only the best pieces ====
def ask_llm(question, best_chunks):
    context = "\n\n---\n\n".join(best_chunks)
    prompt = (
        "Answer the question using ONLY the text below.\n"
        "If the answer is not in the text, say: "
        "\"I could not find that in the document.\"\n\n"
        f"TEXT:\n{context}\n\n"
        f"QUESTION: {question}"
    )
    client = genai.Client()
    for attempt in range(3):
        try:
            reply = client.models.generate_content(model=MODEL, contents=prompt)
            return reply.text
        except Exception:
            if attempt == 2:
                raise
            time.sleep(3)


# ==== PART 7: STEP 6 - The web page the user sees ====
st.title("Chat with your PDF")
uploaded = st.file_uploader("Upload a PDF", type="pdf")

if uploaded is None:
    st.info("Upload a PDF to begin.")
    st.stop()

# Prepare the PDF only once (not on every question)
if st.session_state.get("pdf_name") != uploaded.name:
    with st.spinner("Reading your PDF..."):
        text = read_pdf(uploaded)
        if not text.strip():
            st.error("No text found. This may be a scanned PDF (only pictures).")
            st.stop()
        chunks = split_into_chunks(text)
        embedder = load_embedder()
        vectors = embedder.encode(chunks, normalize_embeddings=True)
    st.session_state.pdf_name = uploaded.name
    st.session_state.chunks = chunks
    st.session_state.vectors = vectors
    st.session_state.messages = []

# Show old messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Wait for a new question
question = st.chat_input("Ask a question about your PDF")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        best = []
        with st.spinner("Thinking..."):
            try:
                best = find_best_chunks(
                    question,
                    st.session_state.chunks,
                    st.session_state.vectors,
                    load_embedder(),
                )
                answer = ask_llm(question, best)
            except Exception as error:
                answer = f"Sorry, something went wrong: {error}"
        st.markdown(answer)
        if best:
            with st.expander("Show the parts of the PDF I used"):
                for number, piece in enumerate(best, start=1):
                    st.write(f"**Part {number}:** {piece}")

    st.session_state.messages.append({"role": "assistant", "content": answer})
