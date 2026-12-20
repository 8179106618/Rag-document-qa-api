from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
store = Chroma(collection_name="docs", embedding_function=embeddings,
               persist_directory="./chroma_db")
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)

PROMPT = """Answer the question using ONLY the context below.
If the answer is not in the context, say "I could not find this in the document."

Context:
{context}

Question: {question}
Answer:"""

def ask(question, k=4):
    hits = store.similarity_search(question, k=k)
    context = "\n\n".join(h.page_content for h in hits)
    answer = llm.invoke(PROMPT.format(context=context, question=question)).text
    pages = sorted({h.metadata["page"] for h in hits})
    return answer, pages

while True:
    q = input("\nAsk a question (or type quit): ")
    if q.strip().lower() == "quit":
        break
    answer, pages = ask(q)
    print("\nAnswer:", answer)
    print("Sources: pages", pages)