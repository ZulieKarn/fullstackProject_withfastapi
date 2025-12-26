from fastapi import FastAPI, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pypdf import PdfReader
from embedder import embed
from chunker import chunk_text
from llm import ask_gemini
from database import SessionLocal
from models import DocumentChunk
import numpy as np

app = FastAPI()

# CORS settings to allow React frontend
origins = [
    "http://localhost:3000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request model for /ask
class AskRequest(BaseModel):
    question: str

@app.post("/upload")
async def upload(file: UploadFile):
    """
    Upload PDF or text file, chunk it, embed and save in DB
    """
    try:
        content = ""

        if file.filename.endswith(".pdf"):
            reader = PdfReader(file.file)
            for page in reader.pages:
                content += page.extract_text() or ""
        else:
            content = (await file.read()).decode(errors="ignore")

        db = SessionLocal()
        for chunk in chunk_text(content):
            db.add(DocumentChunk(content=chunk, embedding=embed(chunk)))
        db.commit()
        db.close()

        return {"status": "indexed"}
    except Exception as e:
        return {"error": str(e)}

@app.post("/ask")
async def ask(request: AskRequest):
    """
    Receive question JSON, find relevant document chunks and get answer
    """
    try:
        question = request.question
        q_vec = embed(question)

        db = SessionLocal()
        # Fetch all chunks (or a reasonable limit)
        chunks = db.query(DocumentChunk).all()
        db.close()

        # Compute cosine similarity in Python
        def cosine_sim(a, b):
            return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

        # Attach similarity scores
        scored = [(c, cosine_sim(q_vec, c.embedding)) for c in chunks]
        # Sort by highest similarity
        top_chunks = sorted(scored, key=lambda x: x[1], reverse=True)[:4]

        context = "\n".join([c.content for c, _ in top_chunks])

        answer = ask_gemini(context, question)
        return {"answer": answer}
    except Exception as e:
        return {"error": str(e)}
