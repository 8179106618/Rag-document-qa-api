import io
import os
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")

app = FastAPI(title="RAG Document Q&A API")
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
store = Chroma(collection_name="docs", embedding_function=embeddings,
               persist_directory="./chroma_db")
llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0)
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)

PROMPT = """Answer the question using ONLY the context below.
If the answer is not in the context, say "I could not find this in the document."

Context:
{context}

Question: {question}
Answer:"""


class Question(BaseModel):
    question: str
    top_k: int = 4


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")
    reader = PdfReader(io.BytesIO(await file.read()))
    docs = [Document(page_content=p.extract_text() or "",
                     metadata={"source": file.filename, "page": i + 1})
            for i, p in enumerate(reader.pages)]
    docs = [d for d in docs if d.page_content.strip()]
    if not docs:
        raise HTTPException(400, "No readable text found in this PDF")
    chunks = splitter.split_documents(docs)
    store.add_documents(chunks)
    return {"file": file.filename, "pages": len(reader.pages), "chunks_stored": len(chunks)}


@app.post("/ask")
def ask(body: Question):
    hits = store.similarity_search(body.question, k=body.top_k)
    if not hits:
        return {"answer": "No documents uploaded yet.", "sources": []}
    context = "\n\n".join(h.page_content for h in hits)
    answer = llm.invoke(PROMPT.format(context=context, question=body.question)).text
    if "could not find" in answer.lower():
        return {"answer": answer, "sources": []}
    sources = sorted({f"{h.metadata.get('source', 'sample.pdf')} (page {h.metadata['page']})"
                      for h in hits})
    return {"answer": answer, "sources": sources}