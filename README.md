# RAG Document Q&A API

Upload PDFs and ask questions. Answers come only from your documents and cite the source page.
If the answer is not in the documents, the API says so instead of guessing.

*Stack:* Python, FastAPI, LangChain, ChromaDB (vector database), Google Gemini API

## How it works
1. POST /upload reads a PDF, splits it into overlapping chunks, creates embeddings, and stores them in ChromaDB.
2. POST /ask embeds the question, retrieves the top-k similar chunks, and sends them with the question to Gemini.
3. The prompt tells the model to answer only from the retrieved context, which reduces hallucination.

## Run locally

python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
uvicorn main:app --reload

Add your Gemini API key to .env, then open http://127.0.0.1:8000/docs to upload a PDF and ask questions.

## Example
Request: {"question": "What are the features of the training program?", "top_k": 4}
Response: {"answer": "...", "sources": ["sample.pdf (page 4)", "sample.pdf (page 5)"]}

## Roadmap
- LangGraph agent with tool calling and memory
- Evaluation on a set of test questions