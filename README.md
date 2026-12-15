# Chat with your PDF

A Python app where you upload a PDF and ask questions about it. Answers come from the document's own text using RAG (Retrieval-Augmented Generation).

## How it works

1. **Read:** `pypdf` extracts the text from the uploaded PDF.
2. **Chunk:** the text is split into overlapping pieces of 800 characters.
3. **Embed:** `sentence-transformers` (`all-MiniLM-L6-v2`, runs locally) converts each chunk into a vector.
4. **Search:** the question is embedded the same way, and `numpy` finds the 3 chunks with the most similar meaning.
5. **Answer:** those chunks and the question are sent to the Gemini API, which answers using only that text.
6. **Show:** Streamlit displays the chat, plus the PDF parts that were used.

## Tech stack

Python, Streamlit, pypdf, sentence-transformers, NumPy, Google Gemini API (`google-genai`)

## Run it locally

```
git clone https://github.com/satrajjaiswal827-code/chat-with-pdf.git
cd chat-with-pdf
python -m pip install -r requirements.txt
```

Get a free API key from Google AI Studio, then set it (PowerShell):

```
$env:GEMINI_API_KEY="your-key-here"
python -m streamlit run app.py
```

## Limitations

- Works only with text-based PDFs. Scanned PDFs need OCR, which is not included.
- Large PDFs take longer to process on the first upload.
- The free Gemini tier has rate limits and can occasionally be busy; the app retries 3 times.
- Answers are only as good as the 3 retrieved chunks.

## Possible improvements

- OCR support for scanned PDFs
- A vector database for faster search on large documents
- Source page numbers in answers
