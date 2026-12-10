# PaperLens – free public website (Gemini + Render)

## Run locally
1. pip install -r requirements.txt
2. export GEMINI_API_KEY=your_key   (Windows: set GEMINI_API_KEY=your_key)
3. uvicorn main:app --reload  → http://localhost:8000

## Launch free
1. Free key: aistudio.google.com → Get API key (no billing needed).
2. Push this folder to a new GitHub repo.
3. render.com → New → Blueprint → pick the repo → paste GEMINI_API_KEY → Deploy.
4. Keep it awake: cron-job.org → new job → your Render URL → every 10 min.

## Notes
- Change model with env var GEMINI_MODEL (default gemini-3.8-flash, 5 req/min free; set GEMINI_MODEL=gemini-3.5-flash-lite for 15/min). If it errors, pick any Flash/Flash-Lite model listed in AI Studio.
- Free tier is rate-limited (~15 requests/min); users see a "wait a minute" message when hit.
- Free-tier prompts may be used by Google for training – avoid confidential papers.
