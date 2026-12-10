import os, io, socket, ipaddress, xml.etree.ElementTree as ET
from urllib.parse import urlparse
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

OA_KEY = os.getenv("OPENALEX_API_KEY")
S2_KEY = os.getenv("S2_API_KEY")
S2_H = {"x-api-key": S2_KEY} if S2_KEY else {}

def _abstract(inv):
    if not inv: return ""
    pos = sorted((i, w) for w, idx in inv.items() for i in idx)
    return " ".join(w for _, w in pos)

INST_CACHE = {}
async def inst_id(c, name):
    k = name.lower().strip()
    if k not in INST_CACHE:
        p = {"search": name, "per_page": 1, "mailto": "paperlens@example.com"}
        if OA_KEY: p["api_key"] = OA_KEY
        res = (await c.get("https://api.openalex.org/institutions", params=p)).json().get("results", [])
        INST_CACHE[k] = res[0]["id"].split("/")[-1] if res else None
    return INST_CACHE[k]

async def openalex(c, q, n, sort, year, oa, inst=None, need_abstract=False):
    f = []
    if inst:
        iid = await inst_id(c, inst)
        if iid: f.append(f"institutions.id:{iid}")
    if need_abstract: f.append("has_abstract:true")
    if year: f.append(f"from_publication_date:{year}-01-01")
    if oa: f.append("is_oa:true")
    p = {"search": q, "per_page": n, "mailto": "paperlens@example.com"}
    if f: p["filter"] = ",".join(f)
    if sort == "cited": p["sort"] = "cited_by_count:desc"
    elif sort == "recent": p["sort"] = "publication_date:desc"
    if OA_KEY: p["api_key"] = OA_KEY
    r = await c.get("https://api.openalex.org/works", params=p)
    out = []
    for w in r.json().get("results", []):
        loc = w.get("primary_location") or {}
        best = w.get("best_oa_location") or {}
        doi = (w.get("doi") or "").replace("https://doi.org/", "")
        out.append({"title": w.get("display_name") or "", "year": w.get("publication_year"),
            "authors": [a["author"]["display_name"] for a in w.get("authorships", [])[:4]],
            "venue": (loc.get("source") or {}).get("display_name") or "",
            "citations": w.get("cited_by_count", 0), "abstract": _abstract(w.get("abstract_inverted_index")),
            "url": w.get("doi") or w.get("id"), "pdf": best.get("pdf_url"), "doi": doi, "source": "OpenAlex"})
    return out

async def arxiv(c, q, n):
    p = {"search_query": f"all:{q}", "sortBy": "submittedDate", "sortOrder": "descending", "max_results": n}
    root = ET.fromstring((await c.get("https://export.arxiv.org/api/query", params=p)).text)
    out = []
    for e in root.findall("a:entry", NS):
        pdf = next((l.get("href") for l in e.findall("a:link", NS) if l.get("title") == "pdf"), None)
        out.append({"title": " ".join(e.findtext("a:title", "", NS).split()), "year": int(e.findtext("a:published", "0", NS)[:4] or 0),
            "authors": [a.findtext("a:name", "", NS) for a in e.findall("a:author", NS)][:4], "venue": "arXiv preprint",
            "citations": None, "abstract": " ".join(e.findtext("a:summary", "", NS).split()),
            "url": e.findtext("a:id", "", NS), "pdf": pdf, "doi": "", "source": "arXiv"})
    return out

async def add_s2(c, papers):
    """Best effort: add TL;DR + citation counts from Semantic Scholar."""
    ids = [f"DOI:{p['doi']}" for p in papers if p["doi"]]
    if not ids: return
    try:
        r = await c.post("https://api.semanticscholar.org/graph/v1/paper/batch",
                         params={"fields": "tldr,citationCount,externalIds"}, json={"ids": ids}, headers=S2_H)
        if r.status_code != 200: return
        by = {(d.get("externalIds") or {}).get("DOI", "").lower(): d for d in r.json() if d}
        for p in papers:
            d = by.get(p["doi"].lower())
            if d:
                p["tldr"] = (d.get("tldr") or {}).get("text")
                if d.get("citationCount") is not None: p["citations"] = max(p["citations"] or 0, d["citationCount"])
    except Exception:
        pass

@app.get("/api/papers")
async def papers(q: str, source: str = "all", sort: str = "relevance", year: int | None = None, oa: bool = False, n: int = 15, inst: str = ""):
    n = min(n, 25); res = []
    if inst: source = "openalex"  # arXiv has no institution data
    async with httpx.AsyncClient(timeout=25) as c:
        if source in ("all", "openalex"):
            try: res += await openalex(c, q, n, sort, year, oa, inst or None)
            except Exception: pass
        if source in ("all", "arxiv"):
            try: res += await arxiv(c, q, 8 if source == "all" else n)
            except Exception: pass
        seen, uniq = set(), []
        for p in res:
            k = p["title"].lower()[:80]
            if k and k not in seen: seen.add(k); uniq.append(p)
        if year: uniq = [p for p in uniq if (p["year"] or 0) >= year]
        if sort == "cited": uniq.sort(key=lambda p: p["citations"] or 0, reverse=True)
        elif sort == "recent": uniq.sort(key=lambda p: p["year"] or 0, reverse=True)
        await add_s2(c, uniq[:25])
    return uniq

@app.get("/api/related")
async def related(doi: str):
    async with httpx.AsyncClient(timeout=20) as c:
        r = await c.get(f"https://api.semanticscholar.org/recommendations/v1/papers/forpaper/DOI:{doi}",
                        params={"fields": "title,year,citationCount,venue,authors,abstract,externalIds,openAccessPdf,url", "limit": 8}, headers=S2_H)
    if r.status_code != 200:
        raise HTTPException(502, "Related papers unavailable right now. Try again in a minute.")
    out = []
    for d in r.json().get("recommendedPapers", []):
        out.append({"title": d.get("title") or "", "year": d.get("year"), "venue": d.get("venue") or "",
            "authors": [a["name"] for a in (d.get("authors") or [])[:4]], "citations": d.get("citationCount"),
            "abstract": d.get("abstract") or "", "url": d.get("url"), "pdf": (d.get("openAccessPdf") or {}).get("url"),
            "doi": (d.get("externalIds") or {}).get("DOI", ""), "source": "Semantic Scholar"})
    return out

def _public(url):
    u = urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname: return False
    try:
        for info in socket.getaddrinfo(u.hostname, None):
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved: return False
    except Exception:
        return False
    return True

class PdfUrl(BaseModel):
    url: str

@app.post("/api/extract-url")
async def extract_url(body: PdfUrl):
    if not _public(body.url):
        raise HTTPException(400, "Invalid link")
    async with httpx.AsyncClient(timeout=60, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0 PaperLens"}) as c:
        r = await c.get(body.url)
    if r.status_code != 200 or not r.content.startswith(b"%PDF") or len(r.content) > 30_000_000:
        raise HTTPException(422, "Full text not available")
    return {"text": pdf_text(r.content)}

@app.post("/api/extract")
async def extract(file: UploadFile = File(...)):
    data = await file.read()
    if file.filename.lower().endswith(".pdf"):
        return {"text": pdf_text(data)}
    return {"text": data.decode("utf-8", "ignore")[:MAX_CHARS]}

LEVELS = {
    "researcher": "Write for an expert researcher. Be precise and technical.",
    "student": "Write for a college student. Explain jargon briefly in brackets.",
    "school": "Write for a curious 10-14 year old. Use very simple words, short sentences, and one everyday analogy. Explain every technical term. Keep it friendly and accurate.",
}

class Paper(BaseModel):
    text: str
    level: str = "student"

SUMMARY_PROMPT = """You summarize research papers for graduate students. Plain text, short dash bullets, sections:
Title and field / Problem / Method / Data or setup / Main findings (wrap 3 most important in **double asterisks**) / Limitations / Why it matters.
Use only the paper's text; write "not stated" if missing."""

@app.post("/api/summarize")
def summarize(p: Paper):
    return {"summary": claude(SUMMARY_PROMPT + "\n" + LEVELS.get(p.level, LEVELS["student"]), [{"role": "user", "content": p.text[:MAX_CHARS]}])}

class Chat(BaseModel):
    text: str
    history: list[dict]  # [{role, content}], ends with user
    level: str = "student"

@app.post("/api/chat")
def chat(c: Chat):
    system = "Answer only from this paper. Be concise. Say so if the paper does not cover it. " + LEVELS.get(c.level, LEVELS["student"]) + "\n\nPAPER:\n" + c.text[:MAX_CHARS]
    msgs = [m for m in c.history if m.get("role") in ("user", "assistant")][-12:]
    return {"answer": claude(system, msgs, 800)}

class Ask(BaseModel):
    history: list[dict]  # full chat, last item = new user question
    level: str = "student"

@app.post("/api/ask")
async def ask(a: Ask):
    """Research chatbot: finds real papers for the question, answers from them with citations."""
    q = a.history[-1]["content"][:300]
    async with httpx.AsyncClient(timeout=25) as c:
        try: ps = await openalex(c, q, 8, "relevance", None, False, need_abstract=True)
        except Exception: ps = []
    ctx = "\n\n".join(f"[{i+1}] {p['title']} ({p['year']}, {p['venue']}, {p['citations']} citations)\n{p['abstract'][:1200]}" for i, p in enumerate(ps))
    system = ("You are PaperLens, a research assistant. Answer using the numbered papers below and cite them like [1], [2]. "
              "If they don't answer the question, say so honestly and give a short general answer marked 'General knowledge:'. "
              "Never invent papers or results. Be concise. " + LEVELS.get(a.level, LEVELS["student"]) + "\n\nPAPERS:\n" + (ctx or "None found."))
    msgs = [m for m in a.history if m.get("role") in ("user", "assistant")][-10:]
    return {"answer": claude(system, msgs, 1200), "sources": ps}

class Domain(BaseModel):
    domain: str

@app.post("/api/overview")
def overview(d: Domain):
    prompt = f"""Overview of current research in "{d.domain}" for a graduate student. Dash bullets:
Hot directions (5-7; wrap 2 most active in **double asterisks**) / Common methods / Open problems / Key journals and conferences / Search keywords.
Do not invent paper titles or authors."""
    return {"overview": claude("You are a concise research guide.", [{"role": "user", "content": prompt}])}

app.mount("/", StaticFiles(directory="static", html=True), name="static")
