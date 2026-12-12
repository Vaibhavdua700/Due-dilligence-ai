# Due Diligence AI

An AI tool that produces a **qualitative due diligence report** on a company for lending decisions. Type a company name and several AI agents search the public web, then the results are assembled into one sourced dashboard.

> **Scope:** qualitative signals only (leadership, legal and regulatory issues, news, market position). It does not analyse financial statements and is **not** a credit decision tool.

## Try the demo (no setup needed)

Open [`demo/dashboard_demo.html`](demo/dashboard_demo.html) in any browser. It shows a sample report for Byju's using saved data. No server and no API key are required.

## What the report contains

| Section | What it shows |
|---|---|
| Company overview | What the company does, founding year, headquarters, products, size |
| Entity map | Subsidiaries, SPVs, holding companies and acquisitions (one level deep), with red flags |
| Leadership | Key people, their current roles, and any legal or reputational concerns |
| News, regulatory and governance | Penalties, court cases, auditor and board changes, sorted by source quality |
| Market and competition | Contract wins and losses, expansion, competitive position |
| Ask a question | Free-text questions answered from a fresh web search, with sources |

## How it works

```
Company name
     |
     v
Entity mapper  (runs first)
     |
     v
Parallel agents: overview | news | regulatory | leadership | governance | market
     |
     v
Collate, de-duplicate, sort by source tier
     |
     v
Dashboard
```

## Design decisions

- **Facts over inference.** Every prompt tells the model to report only what appears in sources, and to leave sentiment as Neutral when unsure.
- **Source tiers.** Findings are labelled 1 (regulators and courts), 2 (established financial press) or 3 (other), and the most reliable sources are shown first.
- **One-level entity mapping.** Only directly related entities are listed, which keeps reports fast and readable.
- **Parallel agents.** Independent agents run at the same time to keep total time low.

## Tech stack

Python, FastAPI, Claude API (with web search tool), plain HTML/CSS/JavaScript frontend.

## Run it yourself

1. Install Python 3.10 or newer.
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Create your key file: copy `.env.example` to `.env` and replace `your_key_here` with your Anthropic API key. The `.env` file is ignored by git and is never uploaded.
4. Start the server from the project folder:
   ```
   python -m uvicorn backend.main:app --port 8000
   ```
5. Open http://localhost:8000 in your browser.

The sample demo is also available at http://localhost:8000/demo.

## Known limitations

- Source tier is currently estimated from the model's output rather than checked against the real URL.
- Companies with common names (for example "ABB") can return results for similarly named companies.
- Results vary between runs because web search results change.
- Reports take 1 to 5 minutes and each one uses API credits.

## Planned improvements

- Verify source tiers from real URLs
- Add country or sector input to disambiguate company names
- Cache reports to save cost and time
- Add automated tests and an accuracy evaluation

## Disclaimer

This is a personal project built for learning and demonstration. Output is based on public web sources, may contain errors, and should always be verified before use in any decision.
