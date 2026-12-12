from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from concurrent.futures import ThreadPoolExecutor, as_completed
import anthropic
import json
import os
import time
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
BASE_DIR = Path(__file__).resolve().parent.parent

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6")

_client = None

def get_client():
    """Create the Claude client on first use so the app can start without a key."""
    global _client
    if _client is None:
        key = os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key.")
        _client = anthropic.Anthropic(api_key=key)
    return _client

# ── TIER SCORING ──────────────────────────────────────────────

TIER_1_SOURCES = [
    "sebi.gov.in", "mca.gov.in", "rbi.org.in", "bseindia.com", "nseindia.com",
    "courtlistener.com", "ecourts.gov.in", "sec.gov", "judiciary.gov.uk",
    "mca21.gov.in", "itat.gov.in", "nclt.gov.in"
]

TIER_2_SOURCES = [
    "reuters.com", "bloomberg.com", "economictimes.indiatimes.com", "livemint.com",
    "thehindubusinessline.com", "financialexpress.com", "moneycontrol.com",
    "ft.com", "wsj.com", "forbes.com", "businessstandard.com",
    "timesofindia.indiatimes.com", "forbesindia.com", "yourstory.com",
    "business-standard.com", "ndtv.com", "thehindu.com"
]

def get_tier_score(url):
    if not url:
        return 3
    url_lower = url.lower()
    for domain in TIER_1_SOURCES:
        if domain in url_lower:
            return 1
    for domain in TIER_2_SOURCES:
        if domain in url_lower:
            return 2
    return 3

# ── CLAUDE API CALL WITH WEB SEARCH ──────────────────────────

def call_claude(prompt, max_tokens=4000):
    response = get_client().messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        tools=[{"type": "web_search_20250305", "name": "web_search"}],
        messages=[{"role": "user", "content": prompt}]
    )
    # Extract text from response — may include tool use blocks
    full_text = ""
    for block in response.content:
        if hasattr(block, "text"):
            full_text += block.text
    return full_text

def parse_json(raw):
    try:
        cleaned = raw.strip()
        # Strip markdown code fences if present
        if "```json" in cleaned:
            cleaned = cleaned.split("```json")[1].split("```")[0].strip()
        elif "```" in cleaned:
            cleaned = cleaned.split("```")[1].split("```")[0].strip()
        return json.loads(cleaned)
    except (json.JSONDecodeError, IndexError):
        print("JSON parsing failed. Raw output:")
        print(raw[:500])
        return None

# ── AGENT 0: COMPANY OVERVIEW ─────────────────────────────────

def run_overview_agent(company_name):
    prompt = f"""Search the web for information about "{company_name}" and extract a company profile.

Search for:
- What the company does, its industry and sector
- When it was founded and where it is headquartered
- Its main products and services
- Its size — employee count, revenue if publicly available

STRICT RULES:
- Only report facts explicitly found in search results. Do not infer or assume.
- Return ONLY a valid JSON array with one object. No explanation, no preamble, no markdown.

JSON format:
[
  {{
    "legal_name": "full legal name of the company",
    "founded": "founding year",
    "headquarters": "city, country",
    "industry": "industry or sector",
    "description": "2-3 sentence description of what the company does",
    "products_services": ["product or service 1", "product or service 2", "product or service 3"],
    "size": "employee count or revenue if available, else unknown"
  }}
]

If no information found, return an empty array: []"""

    raw = call_claude(prompt)
    result = parse_json(raw)
    return result if result is not None else []

# ── AGENT 1: ENTITY MAPPER ────────────────────────────────────

def run_entity_mapper(company_name):
    prompt = f"""Search the web for the corporate structure of "{company_name}".

Search for:
- Direct subsidiaries, SPVs, holding companies, acquisitions, associates, joint ventures
- Personal stakes held by founders or directors in related entities
- Any shell companies or related party concerns

STRICT RULES:
- Only include entities explicitly found in search results. Do not infer or assume.
- Go only ONE level deep — direct relationships only.
- Only add a "flag" field if there is a specific negative signal (e.g. founder personally owns an SPV that is also a vendor, shell company allegations, suspicious ownership overlap). If nothing negative, do not include "flag" at all.
- Entity type must be exactly one of: Subsidiary, SPV, Holding Company, Acquisition, Associate, Joint Venture.
- Maximum 15 related entities. Prioritize the most significant ones.
- Return ONLY a valid JSON array. No explanation, no preamble, no markdown.

JSON format:
[
  {{
    "name": "entity name",
    "type": "Subsidiary or SPV or Holding Company or Acquisition or Associate or Joint Venture",
    "relationship": "1-2 sentences: key fact about this entity",
    "flag": "only include this field if negative — short reason why"
  }}
]

If no related entities found, return an empty array: []"""

    raw = call_claude(prompt)
    result = parse_json(raw)
    if result is None or not isinstance(result, list):
        return {"main_entity": company_name, "related_entities": []}
    return {"main_entity": company_name, "related_entities": result}

# ── AGENT 2: NEWS & SENTIMENT ─────────────────────────────────

def run_news_agent(company_name):
    prompt = f"""Search the web for news about "{company_name}" from the last 4 years (2021-2025).

Search for:
- Fraud, scandal, or legal allegations involving "{company_name}"
- Leadership controversies or sudden exits at "{company_name}"
- Regulatory penalties or notices against "{company_name}"
- Financial distress signals — bankruptcy, default, insolvency
- Major positive developments — large contracts, awards, expansions

STRICT RULES:
- Only report facts explicitly found in search results. Do not infer or assume.
- Only extract findings specifically about "{company_name}". Ignore findings about similarly named companies.
- Each finding must have a source name and date. If date not available write "date not found".
- entity_involved must name the specific person or entity the finding is about.
- Sentiment must be exactly one of: Positive, Negative, Neutral.
- Only mark Positive or Negative if highly confident. If unsure, mark Neutral.
- Return ONLY a valid JSON array. No explanation, no preamble, no markdown.

JSON format:
[
  {{
    "detail": "1 short sentence — maximum 25 words",
    "entity_involved": "specific person or entity this finding is about",
    "source": "publication or website name",
    "date": "date as found in source or date not found",
    "tier_score": 1 or 2 or 3,
    "sentiment": "Positive or Negative or Neutral"
  }}
]

If no relevant findings, return an empty array: []"""

    raw = call_claude(prompt)
    result = parse_json(raw)
    return result if result is not None else []

# ── AGENT 3: REGULATORY & LEGAL ──────────────────────────────

def run_regulatory_agent(company_name):
    prompt = f"""Search the web for regulatory and legal actions involving "{company_name}" from the last 4 years (2021-2025).

Search for:
- Regulatory penalties, show cause notices, orders by SEBI, RBI, MCA, NCLT, SEC, FTC, or any authority
- Court cases, lawsuits, arbitration filed against "{company_name}" or its leadership
- Tax enforcement, GST notices, income tax raids
- Insolvency or bankruptcy proceedings
- Criminal investigations or charges

STRICT RULES:
- Only report facts explicitly found in search results. Do not infer or assume.
- Only extract findings specifically about "{company_name}". Ignore findings about similarly named companies.
- Each finding must have a source name and date. If date not available write "date not found".
- entity_involved must name the specific person, authority, or entity.
- Sentiment: Penalty/violation/adverse judgment = Negative. Case dismissed/cleared = Positive. Unsure = Neutral.
- Return ONLY a valid JSON array. No explanation, no preamble, no markdown.

JSON format:
[
  {{
    "detail": "1 short sentence — maximum 25 words",
    "entity_involved": "specific person, authority, or entity this finding is about",
    "source": "publication or website name",
    "date": "date as found in source or date not found",
    "tier_score": 1 or 2 or 3,
    "sentiment": "Positive or Negative or Neutral"
  }}
]

If no relevant findings, return an empty array: []"""

    raw = call_claude(prompt)
    result = parse_json(raw)
    return result if result is not None else []

# ── AGENT 4: LEADERSHIP & KEY PEOPLE ─────────────────────────

def run_leadership_agent(company_name):
    prompt = f"""Search the web for information about the key people at "{company_name}".

Search for:
- Current leadership team — founders, CEO, CFO, directors, board members
- Any personal lawsuits, criminal cases, or fraud allegations against individuals
- Directors on RBI defaulter list, SEBI debarred list, or MCA disqualified list
- Sudden or controversial resignations — where did they go next
- Current position of key people — still at the company or moved on

STRICT RULES:
- Only report facts explicitly found in search results. Do not infer or assume.
- Only include findings about individual people — never include findings about the company itself as an entity.
- Do not include entries where person name contains: ltd, limited, inc, pvt, corp, company.
- Each finding must have a source name and date. If date not available write "date not found".
- current_company: if still at "{company_name}" write the company name. If moved, write new company. If unknown write "unknown".
- Sentiment: Criminal case/fraud/disqualification = Negative. Strong track record/award = Positive. Background info = Neutral.
- Return ONLY a valid JSON array. No explanation, no preamble, no markdown.

JSON format:
[
  {{
    "person": "full name of the individual",
    "role": "their role at {company_name}",
    "current_position": "their most recent known position",
    "current_company": "company they are currently associated with or unknown",
    "detail": "1 short sentence — maximum 25 words",
    "source": "publication or website name",
    "date": "date as found in source or date not found",
    "tier_score": 1 or 2 or 3,
    "sentiment": "Positive or Negative or Neutral"
  }}
]

If no relevant findings, return an empty array: []"""

    raw = call_claude(prompt)
    result = parse_json(raw)
    return result if result is not None else []

# ── AGENT 5: CORPORATE GOVERNANCE ────────────────────────────

def run_governance_agent(company_name):
    prompt = f"""Search the web for corporate governance information about "{company_name}" from the last 4 years (2021-2025).

Search for:
- Auditor resignations, replacements, or qualified audit opinions
- CFO or finance head changes — especially sudden or unexplained exits
- Board director appointments and resignations
- Delayed or restated financial statements
- Related party transactions — especially loans to promoters or conflicts of interest

STRICT RULES:
- Only report facts explicitly found in search results. Do not infer or assume.
- Only extract findings specifically about "{company_name}". Ignore findings about similarly named companies.
- Each finding must have a source name and date. If date not available write "date not found".
- entity_involved must name the specific person or firm.
- Auditor resignation = Negative. New auditor appointment alone = Neutral. Qualified opinion = Negative. Multiple board resignations = Negative.
- Related party transactions are Neutral unless conflict of interest is explicitly stated.
- category must be exactly one of: Auditor Change, Board Change, CFO Change, Financial Reporting, Related Party.
- Return ONLY a valid JSON array. No explanation, no preamble, no markdown.

JSON format:
[
  {{
    "category": "Auditor Change or Board Change or CFO Change or Financial Reporting or Related Party",
    "detail": "1 short sentence — maximum 25 words",
    "entity_involved": "specific person or firm this finding is about",
    "source": "publication or website name",
    "date": "date as found in source or date not found",
    "tier_score": 1 or 2 or 3,
    "sentiment": "Positive or Negative or Neutral"
  }}
]

If no relevant findings, return an empty array: []"""

    raw = call_claude(prompt)
    result = parse_json(raw)
    return result if result is not None else []

# ── AGENT 6: MARKET & COMPETITIVE ────────────────────────────

def run_market_agent(company_name):
    prompt = f"""Search the web for market and competitive information about "{company_name}" from the last 4 years (2021-2025).

Search for:
- Major contract wins or government deals
- Strategic partnerships or notable client acquisitions
- Geographic or product expansion
- Loss of key clients or contract terminations
- Market share trends — growing or shrinking
- Industry tailwinds or headwinds affecting "{company_name}"
- How "{company_name}" compares to key competitors

STRICT RULES:
- Only report facts explicitly found in search results. Do not infer or assume.
- Only extract findings specifically about "{company_name}". Ignore findings about similarly named companies.
- Each finding must have a source name and date. If date not available write "date not found".
- Sentiment: Contract wins/expansion/strong position = Positive. Client losses/exit/shrinking share = Negative. General industry context = Neutral.
- category must be exactly one of: Contract Win, Contract Loss, Market Expansion, Market Exit, Competitive Position, Industry Context.
- Return ONLY a valid JSON array. No explanation, no preamble, no markdown.

JSON format:
[
  {{
    "category": "Contract Win or Contract Loss or Market Expansion or Market Exit or Competitive Position or Industry Context",
    "detail": "1 short sentence — maximum 25 words",
    "source": "publication or website name",
    "date": "date as found in source or date not found",
    "tier_score": 1 or 2 or 3,
    "sentiment": "Positive or Negative or Neutral"
  }}
]

If no relevant findings, return an empty array: []"""

    raw = call_claude(prompt)
    result = parse_json(raw)
    return result if result is not None else []

# ── ORCHESTRATOR ──────────────────────────────────────────────

def run_due_diligence(company_name):
    print(f"Starting due diligence for: {company_name}")
    start_time = time.time()

    # Step 1: Entity mapper runs first — sequential
    print("→ Running Agent 0: Entity Mapper...")
    entity_map = run_entity_mapper(company_name)
    if isinstance(entity_map, list):
        entity_map = {"main_entity": company_name, "related_entities": entity_map}
    print(f"  Done. Found {len(entity_map.get('related_entities', []))} related entities.")

    # Step 2: All research agents run in parallel
    agents = {
        "overview":   (run_overview_agent,   "Company Overview"),
        "news":       (run_news_agent,        "News & Sentiment"),
        "regulatory": (run_regulatory_agent,  "Regulatory & Legal"),
        "leadership": (run_leadership_agent,  "Leadership & Key People"),
        "governance": (run_governance_agent,  "Corporate Governance"),
        "market":     (run_market_agent,      "Market & Competitive")
    }

    findings = {}
    print("→ Running research agents in parallel...")
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = {
            executor.submit(fn, company_name): key
            for key, (fn, label) in agents.items()
        }
        for future in as_completed(futures):
            key   = futures[future]
            label = agents[key][1]
            try:
                result = future.result()
                findings[key] = result
                print(f"  ✓ {label} — {len(result)} findings")
            except Exception as e:
                print(f"  ✗ {label} — failed: {e}")
                findings[key] = []

    elapsed = round(time.time() - start_time, 1)
    print(f"\nCompleted in {elapsed}s")

    # Step 3: Deduplicate leadership by person name — keep Negative over Neutral
    seen_people = {}
    for f in findings.get("leadership", []):
        name = f.get("person", "")
        # Skip if person name looks like a company
        if any(w in name.lower() for w in ["ltd", "limited", "inc", "pvt", "corp", "company"]):
            continue
        if name not in seen_people:
            seen_people[name] = f
        else:
            if f.get("sentiment") == "Negative" and seen_people[name].get("sentiment") != "Negative":
                seen_people[name] = f
    findings["leadership"] = list(seen_people.values())

    # Step 4: Merge news + regulatory + governance into unified news table
    unified_news = []

    for f in findings.get("news", []):
        unified_news.append({
            "date":            f.get("date", "date not found"),
            "source":          f.get("source", ""),
            "tier_score":      f.get("tier_score", 3),
            "entity_involved": f.get("entity_involved", ""),
            "detail":          f.get("detail", ""),
            "sentiment":       f.get("sentiment", "Neutral"),
            "agent":           "News"
        })

    for f in findings.get("regulatory", []):
        unified_news.append({
            "date":            f.get("date", "date not found"),
            "source":          f.get("source", ""),
            "tier_score":      f.get("tier_score", 3),
            "entity_involved": f.get("entity_involved", ""),
            "detail":          f.get("detail", ""),
            "sentiment":       f.get("sentiment", "Neutral"),
            "agent":           "Regulatory"
        })

    for f in findings.get("governance", []):
        unified_news.append({
            "date":            f.get("date", "date not found"),
            "source":          f.get("source", ""),
            "tier_score":      f.get("tier_score", 3),
            "entity_involved": f.get("entity_involved", ""),
            "detail":          f.get("detail", ""),
            "sentiment":       f.get("sentiment", "Neutral"),
            "agent":           "Governance"
        })

    # Sort by tier first, then date
    unified_news.sort(key=lambda x: (x["tier_score"], x["date"] == "date not found", x["date"]))

    return {
        "company":         company_name,
        "main_entity":     entity_map.get("main_entity", company_name),
        "generated_at":    time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": elapsed,
        "overview":        findings.get("overview", []),
        "entity_map":      entity_map,
        "reports": {
            "leadership": {
                "label":    "Leadership & Key People",
                "findings": findings.get("leadership", [])
            },
            "news": {
                "label":    "News, Regulatory & Governance",
                "findings": unified_news
            },
            "market": {
                "label":    "Market & Competitive",
                "findings": findings.get("market", [])
            }
        }
    }

# ── API ENDPOINTS ─────────────────────────────────────────────

class ReportRequest(BaseModel):
    company_name: str

class QuestionRequest(BaseModel):
    company_name: str
    question: str

@app.post("/run")
async def run_report(req: ReportRequest):
    report = run_due_diligence(req.company_name)
    return report

@app.post("/ask")
async def ask_question(req: QuestionRequest):
    prompt = f"""Search the web to answer this specific question about "{req.company_name}":

Question: {req.question}

STRICT RULES:
- Only use facts explicitly found in search results. Do not infer or assume.
- Only answer based on information specifically about "{req.company_name}". Ignore similarly named companies.
- If the answer is not found in search results, say "No relevant information found in available sources."
- Cite the source name and date for every fact you mention.
- Keep the answer concise — maximum 5 sentences.
- Return ONLY a valid JSON object. No explanation, no preamble, no markdown.

JSON format:
{{
  "answer": "your answer here, citing sources inline",
  "sources": [
    {{
      "name": "source publication name",
      "date": "date as found in source or date not found",
      "tier_score": 1 or 2 or 3
    }}
  ]
}}"""

    raw = call_claude(prompt, max_tokens=2000)
    result = parse_json(raw)

    if result is None:
        return {
            "question": req.question,
            "answer":   "Could not process the answer. Please try again.",
            "sources":  []
        }

    return {
        "question": req.question,
        "answer":   result.get("answer", "No relevant information found."),
        "sources":  result.get("sources", [])
    }

@app.get("/")
async def serve_dashboard():
    return FileResponse(BASE_DIR / "frontend" / "index.html")

@app.get("/demo")
async def serve_demo():
    return FileResponse(BASE_DIR / "demo" / "dashboard_demo.html")

@app.get("/health")
async def health():
    return {"status": "ok"}
