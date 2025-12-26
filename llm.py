import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

model = genai.GenerativeModel("gemini-1.5-flash")

def ask_gemini(context: str, question: str) -> str:
    prompt = f"""
You are a strict RAG system.
Answer ONLY using the context.
If not found, say "Not found in document."

Context:
{context}

Question: {question}
"""
    return model.generate_content(prompt).text
