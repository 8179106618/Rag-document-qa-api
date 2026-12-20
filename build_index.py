from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

reader = PdfReader("sample.pdf")
docs = [Document(page_content=p.extract_text() or "", metadata={"page": i + 1})
        for i, p in enumerate(reader.pages)]
docs = [d for d in docs if d.page_content.strip()]

splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
chunks = splitter.split_documents(docs)

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
store = Chroma(collection_name="docs", embedding_function=embeddings,
               persist_directory="./chroma_db")
store.add_documents(chunks)
print("Stored chunks:", len(chunks))

results = store.similarity_search("What courses are offered?", k=3)
for r in results:
    print("Page", r.metadata["page"], ":", r.page_content[:150].replace("\n", " "))
    print()