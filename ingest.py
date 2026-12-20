from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

reader = PdfReader("sample.pdf")
pages = [p.extract_text() or "" for p in reader.pages]
text = "\n".join(pages)

splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
chunks = splitter.split_text(text)

print("Pages:", len(pages))
print("Chunks:", len(chunks))
print("--- First chunk ---")
print(chunks[0])