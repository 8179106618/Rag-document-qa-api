from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
reply = llm.invoke("Explain what an API is to a 10 year old in 2 lines")
print(reply.text)