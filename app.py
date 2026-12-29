from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from detector.core import Detector

app = FastAPI(title="Plagiarism Detector")
ROOT = Path(__file__).parent
det = Detector()
for f in sorted((ROOT / "data/corpus").glob("*.txt")):
    det.add(f.stem, f.read_text(encoding="utf-8"))

class Doc(BaseModel):
    doc_id: str = Field(min_length=1, max_length=100)
    text: str = Field(min_length=1, max_length=20000)

class Submission(BaseModel):
    text: str = Field(min_length=1, max_length=20000)
    top_k: int = Field(5, ge=1, le=20)

@app.get("/")
def home():
    return FileResponse(ROOT / "static/index.html")

@app.post("/index")
def index(d: Doc):
    try: det.add(d.doc_id, d.text)
    except ValueError as e: raise HTTPException(409, str(e))
    return {"ok": True}

@app.post("/analyze")
def analyze(s: Submission):
    return det.analyze(s.text, s.top_k)
