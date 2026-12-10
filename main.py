import os, io, xml.etree.ElementTree as ET
import httpx
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pypdf import PdfReader
from google import genai
from google.genai import types

app = FastAPI(title="PaperLens")
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
MAX_CHARS = 60000
NS = {"a": "http://www.w3.org/2005/Atom"}

def claude(system, messages, max_tokens=1500):
    """Ask Gemini. messages: [{role: user|assistant, content}]"""
    contents = [types.Content(role="model" if m["role"] == "assistant" else "user",
                              parts=[types.Part(text=m["content"])]) for m in messages]
    try:
        r = client.models.generate_content(model=MODEL, contents=contents,
            config=types.GenerateContentConfig(system_instruction=system, max_output_tokens=max_tokens))
    except Exception as e:
        if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
            raise HTTPException(429, "Free AI limit reached. Wait a minute and try again.")
        raise HTTPException(502, "AI request failed. Try again.")
    return r.text or "No answer returned. Try again."

def pdf_text(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    return "\n".join((p.extract_text() or "") for p in reader.pages)[:MAX_CHARS]

@app.get("/api/papers")
async def papers(q: str, n: int = 12):
    """Latest papers from arXiv for a domain/keyword."""
    params = {"search_query": f"all:{q}", "sortBy": "submittedDate", "sortOrder": "descending", "max_results": min(n, 30)}
    async with httpx.AsyncClient(timeout=20) as c:
        r = await c.get("https://export.arxiv.org/api/query", params=params)
    root = ET.fromstring(r.text)
    out = []
    for e in root.findall("a:entry", NS):
        pdf = next((l.get("href") for l in e.findall("a:link", NS) if l.get("title") == "pdf"), None)
        out.append({
            "title": " ".join(e.findtext("a:title", "", NS).split()),
            "authors": [a.findtext("a:name", "", NS) for a in e.findall("a:author", NS)][:4],
            "published": e.findtext("a:published", "", NS)[:10],
            "abstract": " ".join(e.findtext("a:summary", "", NS).split()),
            "url": e.findtext("a:id", "", NS), "pdf": pdf})
    return out

class PdfUrl(BaseModel):
    url: str

@app.post("/api/extract-url")
async def extract_url(body: PdfUrl):
    if not body.url.startswith("https://arxiv.org/") and not body.url.startswith("http://arxiv.org/"):
        raise HTTPException(400, "Only arXiv PDFs are supported")
    async with httpx.AsyncClient(timeout=60, follow_redirects=True) as c:
        r = await c.get(body.url)
    return {"text": pdf_text(r.content)}

@app.post("/api/extract")
async def extract(file: UploadFile = File(...)):
    data = await file.read()
    if file.filename.lower().endswith(".pdf"):
        return {"text": pdf_text(data)}
    return {"text": data.decode("utf-8", "ignore")[:MAX_CHARS]}

class Paper(BaseModel):
    text: str

SUMMARY_PROMPT = """You summarize research papers for graduate students. Plain text, short dash bullets, sections:
Title and field / Problem / Method / Data or setup / Main findings (wrap 3 most important in **double asterisks**) / Limitations / Why it matters.
Use only the paper's text; write "not stated" if missing."""

@app.post("/api/summarize")
def summarize(p: Paper):
    return {"summary": claude(SUMMARY_PROMPT, [{"role": "user", "content": p.text[:MAX_CHARS]}])}

class Chat(BaseModel):
    text: str
    history: list[dict]  # [{role, content}], ends with user

@app.post("/api/chat")
def chat(c: Chat):
    system = "Answer only from this paper. Be concise. Say so if the paper does not cover it.\n\nPAPER:\n" + c.text[:MAX_CHARS]
    msgs = [m for m in c.history if m.get("role") in ("user", "assistant")][-12:]
    return {"answer": claude(system, msgs, 800)}

class Domain(BaseModel):
    domain: str

@app.post("/api/overview")
def overview(d: Domain):
    prompt = f"""Overview of current research in "{d.domain}" for a graduate student. Dash bullets:
Hot directions (5-7; wrap 2 most active in **double asterisks**) / Common methods / Open problems / Key journals and conferences / Search keywords.
Do not invent paper titles or authors."""
    return {"overview": claude("You are a concise research guide.", [{"role": "user", "content": prompt}])}

app.mount("/", StaticFiles(directory="static", html=True), name="static")
