# Enhanced Fundamental Analysis — Feature Documentation

**Module**: `utils/fundamental_analyzer.py` (pipeline) + `utils/fundamental_renderer.py` (Streamlit UI)
**Top-level entry point**: `analyze_fundamentals(symbol, stock_name)` → `models.FundamentalAnalysis`
**Persistence table**: `stock_fundamentals` (PostgreSQL, Alembic migration `0004`)
**Analysis version**: `v3`

---

## 1. Overview

The Enhanced Fundamental Analysis (FA) feature generates a single, unified
fundamentals report for an Indian (NSE/BSE) stock. It is composed of **eight
sub-analyses** that fan out in parallel; the output is a JSON-serialisable
`FundamentalAnalysis` pydantic model that the Streamlit renderer turns into an
8-section dashboard (with tables, Plotly charts and source links).

Each sub-analysis is independent — a failure in one section does not break the
others. Every section also carries a `SectionStatus` block with
`available / confidence / notes / sources` so the UI can show *why* a section
is empty instead of leaving the user guessing.

### Section index

| # | Section | Primary source(s) | Method |
|---|---------|-------------------|--------|
| 1 | 5-Year Financial Trends | screener.in | HTML scrape |
| 2 | Director / Promoter Profiles | Company website + Tavily + Annual reports | Search + LLM extraction |
| 3 | Political Relations | Tavily (open web news) | Search + LLM extraction |
| 4 | News & Sentiment | Tavily (10 financial domains) + NSE corporate filings | Search + LLM tag + NSE API |
| 5 | Legal / Criminal Cases | Tavily (news + SEBI/BSE/NSE/RBI domains) | Search + LLM extraction |
| 6 | Promoter Investments | Tavily (group / related-party / subsidiary search) | Search + LLM extraction |
| 7 | Portfolio Performance | yfinance | API lookup for each listed entry from §6 |
| 8 | Promoter Pledge / Loans Against Shares | screener.in (Pros/Cons + shareholding table) + NSE SAST/PIT API | Scrape + Official API |

---

## 2. High-level architecture

```
                   analyze_fundamentals(symbol, name)
                                |
                         [ DB cache check ]
                                |
              (miss)            |            (hit)
                                v
        ─────────── ThreadPoolExecutor (max 8 workers) ────────────
        |        |         |        |         |        |        |
        v        v         v        v         v        v        v
   Financials  Directors  News  Investments Pledge  Political  Legal
   (screener)  (Tavily +  (Tavily (Tavily +  (screener (Tavily   (Tavily
               LLM)       + NSE)  yfinance)  + NSE)    + LLM)    + LLM)
                                |
                       [ Merge into FundamentalAnalysis ]
                                |
                        [ Persist to Postgres ]
                                |
                                v
                         render_fundamental_analysis()
```

The orchestrator gives the Directors section a 15-second head start so the
Political and Legal sections can pick up director names for per-director
queries. If Directors runs longer than 15s, Political / Legal dispatch at
company-level only — this keeps total wall-clock under ~90s per fresh run.

---

## 3. Section-by-section data sourcing

### Section 1 — 5-Year Financial Trends

| Aspect | Detail |
|--------|--------|
| **Source** | [screener.in](https://www.screener.in) — public company page |
| **Fetch method** | HTML scrape via `requests` + `BeautifulSoup`, parsed table-by-section-id |
| **Code path** | `_fetch_financial_trend()` → `_parse_screener_table()` → `_build_trend_points()` |
| **Cached** | Yes — page soup cached for 5 min in-process; shared with §8 Pledge |

**What is fetched:**

The scraper pulls six sections from the screener.in company page:

1. **Profit & Loss table** (`section#profit-loss`)
   - Sales / Revenue (most recent 5 fiscal years)
   - Operating Profit / EBITDA
   - Net Profit / PAT
   - EPS
   - Operating Margin %
2. **Balance Sheet table** (`section#balance-sheet`)
   - Borrowings / Total Debt
3. **Ratios table** (`section#ratios`)
   - ROCE % (read directly)
   - ROE % is **computed**, not read — screener.in's `#ratios` table doesn't expose a historical ROE row (only the `#top-ratios` sidebar shows the latest TTM value). The analyzer computes it per fiscal year as
     `ROE_t = PAT_t / average(shareholders_equity_{t-1}, shareholders_equity_t)`
     where shareholders_equity = `Equity Capital` + `Reserves` (from the balance-sheet table). When the prior-year equity is missing the closing balance is used instead.
4. **Quarterly table** (`section#quarters`) — last 8 quarters of the same metrics
5. **Shareholding pattern** (`section#shareholding`) — last 12 quarters
   - Promoter %, FII %, DII %, Public %, Government %
6. **Corporate actions** (`section#documents` / `section#announcements`)
   - Dividend / buyback / split / bonus / rights announcements

**Output model**: `FinancialTrend { yearly[], quarterly[], shareholding[], corporate_actions[] }`

---

### Section 2 — Director / Promoter Profiles

| Aspect | Detail |
|--------|--------|
| **Sources** | (a) Tavily search across the open web (annual reports, governance pages, news), (b) direct scrape of the top 2–3 leadership / board / governance pages from the search results |
| **Fetch method** | Two complementary Tavily queries (governance angle + named-roles angle) → URL-dedupe → direct HTML fetch of any URL whose path contains `leadership / board / director / management / governance / about-us / team / kmp / investor-relations/corporate` → all snippets + page text fed into one LLM extraction call (OpenRouter, JSON schema response) |
| **Code path** | `_fetch_directors()` and `_fetch_departed_directors()` |
| **Fallback** | If first LLM pass returns 0 directors, retry with a minimal `{name, designation, since_year}` schema |

**Tavily search queries used:**
```
"{name} {symbol} board of directors management profile background other directorships annual report corporate governance"
"{name} {symbol} CEO chairman managing director CFO COO executives leadership team key managerial personnel 2025 2026"
```

**Output is now split into two distinct lists** (v3 — board vs leadership):

`board_members[]` — statutory directors filed under SEBI LODR / Companies Act §149:
- `name`
- `designation` (verbatim from filings)
- `director_type` — `chairman` / `independent` / `non_independent_executive` / `non_independent_non_executive` / `executive`
- `is_chairman` — bool; the renderer surfaces the chairman as the first entry with a 👑 badge
- `is_board_member = True`
- `since_year`, `appointment_date`
- `din` — Director Identification Number (when surfaced)
- `background`, `other_directorships`, `source_links`
- `source_tag` — `nse_filing` / `bse_filing` / `annual_report` / `company_site` / `news` / `tavily`

`senior_leadership[]` — C-suite executives and KMP who are NOT on the statutory board (CFO, CTO, CIO, CHRO, CMO, COO, General Counsel, business heads). Same fields as above but with `is_board_member = False` and `director_type = "c_suite"`.

`directors[]` is kept as a union list for backward compatibility with `v2` cached payloads.

The LLM prompt now contains an explicit "DO NOT include CFO/CTO/CIO/CHRO/CMO/General Counsel under board_members unless the snippets EXPLICITLY say they are on the board" directive — this fixes the prior v2 behaviour of conflating C-suite with board.

**Departed directors** (separate sub-query, last 5 years window):
- `name`, `designation`, `departure_year`, `departure_reason` (resigned / retired / term ended / removed), `source_links`

**Output model**: `DirectorBlock { directors[], departed_directors[] }`

**Note for client**: PDF results from Tavily are excluded from the LLM input
because Tavily's PDF text extraction produces noisy output that poisons the
JSON output. PDFs still appear in the `sources` list so the user can click
through to the primary annual report.

---

### Section 3 — Political Relations

| Aspect | Detail |
|--------|--------|
| **Sources** | Tavily (open-web news) — multi-angle search |
| **Fetch method** | Three company-level queries + up to three per-director queries (top 3 directors from §2), all fanned out in parallel; results deduped by URL and passed to a single LLM extraction call |
| **Code path** | `_fetch_political()` |
| **Disclaimer** | Best-effort flag, not authoritative. ECI has no public API, and electoral-bond data was struck down by the Supreme Court in February 2024 |

**Tavily search queries used:**
```
1) "{name} {symbol} government stake ownership ministry appointment chairman board nominee public sector"
2) "{name} {symbol} electoral bond donation political party contribution funding corporate political"
3) "{name} {symbol} government contract policy regulation lobbying political controversy minister"
+ per director: "\"{director}\" {symbol} political affiliation party election contested government nominee bureaucrat appointment"
```

**Entity attribution (v3):** every connection carries an `entity_scope` field so the renderer can distinguish actions by the **listed company** from actions by the **promoter group / parent**. The Tata Sons Progressive Electoral Trust donation, for example, is a *promoter-group* action — not a TCS Ltd action — and the renderer surfaces a "Promoter Group" chip + a yellow disclaimer banner ("Attributed to promoter group, not the listed entity directly") so investors don't mis-read the source of funds. The auto-promote rule re-tags a finding from `listed_entity` to `promoter_group` whenever the finding mentions Tata Sons / Reliance Industries Ltd / Electoral Trust / promoter group / parent company / holding company.

**What is fetched per finding:**
- `subject` — company name OR specific director / executive named
- `finding` — concrete details (% stakes, ministry, appointment year, contract size)
- `entity_scope` — `listed_entity` / `promoter_group` / `parent` / `subsidiary`
- `donor_entity` — exact legal entity name when scope ≠ listed_entity (e.g. "Tata Sons Pvt Ltd via Progressive Electoral Trust")
- `amount` — exact figure verbatim from the snippet (e.g. "Rs 757.6 Cr")
- `period` — fiscal/calendar year referenced
- `source_tag` — `eci` / `annual_report` / `news` / `tavily`
- `category` — one of:
  - `government_ownership` — central/state government holding a stake (e.g. "GoI owns 60.41% through President of India")
  - `political_appointment` — chairman/director appointed by ACC, MoP, ministry; ex-IAS / ex-IPS on board
  - `donation` — electoral-bond purchases, party donations
  - `affiliation` — director/promoter aligned with a party or contested elections
  - `controversy` — political/governance scandal
  - `regulatory` — major regulatory / ministerial decision affecting the company
  - `contracts` — significant government contract dependence (Defence MoUs, PSU supply)
  - `other`
- `confidence` — high / medium / low
- `source_links`

**Output model**: `PoliticalBlock { connections[] }`

---

### Section 4 — News & Sentiment

| Aspect | Detail |
|--------|--------|
| **Sources** | (a) Tavily restricted to 10 financial-news domains, (b) NSE corporate announcements API (`utils/nse_client.fetch_announcements`) |
| **Fetch method** | Two Tavily queries in parallel → dedupe by lowercased title prefix → single LLM bulk-classification call (sentiment + category per headline) → append NSE filings of the last 90 days |
| **Code path** | `_fetch_news()` |

**Financial domains queried:**
moneycontrol.com, economictimes.indiatimes.com, livemint.com,
financialexpress.com, business-standard.com, thehindubusinessline.com,
reuters.com, bloombergquint.com, ndtvprofit.com, investing.com

**NSE augmentation source**: `https://www.nseindia.com/api/corporate-announcements` — board meetings, dividends, allotments, results notifications (last 90 days, capped at 15 items).

NSE responses use a boilerplate `attchmntText` ("{Company} has informed the Exchange…"); the analyzer rewrites the title as `"{desc}: {detail-after-'regarding/about/informing'}"` so each filing renders distinctly (e.g. *"Record Date: …"*, *"Shareholders meeting: Notice of AGM on Jun 9, 2026"*). Dedupe against Tavily hits uses both `(title[:60])` and `(link, published)` so two distinct filings with similar headlines are no longer collapsed into one.

**What is fetched per news item:**
- `title`
- `publisher` — derived from the URL domain, or "NSE" for exchange filings
- `link` — direct URL
- `summary` — Tavily-extracted snippet (up to 300 chars)
- `published` — publication date when available
- `sentiment` — positive / negative / neutral (LLM-tagged; strict — only materially adverse news is flagged negative)
- `category` — earnings / regulatory / governance / management / macro / other

**Aggregate metrics**: `positive`, `negative`, `neutral` counters.

**Output model**: `NewsBlock { items[], positive, negative, neutral }`

---

### Section 5 — Legal / Criminal Cases

| Aspect | Detail |
|--------|--------|
| **Sources** | Tavily across financial news domains + sebi.gov.in, bseindia.com, nseindia.com, rbi.org.in |
| **Fetch method** | Five legal-facet queries + up to three per-director queries (top 3 from §2), parallel fan-out, LLM extraction with permissive prompt |
| **Code path** | `_fetch_legal()` |
| **Disclaimer** | Best-effort — eCourts and SEBI have no public structured feed; this aggregates what is publicly reported |

**Tavily search queries used:**
```
1) "{name} {symbol} SEBI order penalty show cause notice consent settlement insider trading market manipulation"
2) "{name} {symbol} RBI CCI SFIO Enforcement Directorate ED investigation FIR raid"
3) "{name} {symbol} court case NCLT NCLAT high court Supreme Court writ petition criminal civil litigation"
4) "{name} {symbol} income tax GST customs dispute demand notice contingent liability tax tribunal ITAT"
5) "{name} {symbol} wilful defaulter NPA fraud whistleblower governance scandal allegations"
+ per director: "\"{director}\" {symbol} SEBI case fraud allegation FIR court investigation penalty"
```

**Case resolution tracking (v3):** the Epic Systems audit revealed that the analyzer was reporting an *intermediate* appellate figure (`$420 M`) as if it were final, when the U.S. Supreme Court had already rejected TCS's last appeal in November 2023 with settled damages of `$140 M`. The schema now requires the LLM to track:
- `case_status` — `active` / `appealed` / `final` / `settled` / `dismissed` / `closed` / `unknown`
- `jurisdiction` — the exact court name with district / state (quoted verbatim from snippets)
- `original_award` — the FIRST verdict / penalty figure stated
- `final_amount` — the MOST RECENT figure after appeals / settlements
- `last_updated` — date of the most recent material development
- `entity_scope` — same as Political section, so a director-level case isn't mis-attributed to the listed company

A 6th Tavily query was added that explicitly hunts for the *latest* status ("appeal dismissed", "settlement final", "damages reduced", "verdict 2024 2025 2026"). The parser also auto-promotes `case_status` to `final` / `settled` / `dismissed` whenever the summary contains a Supreme-Court-rejection / settlement / dismissal marker — catching the LLM's tendency to leave status unknown.

**What is fetched per case:**
- `subject` — company or named director / executive
- `case_type` — one of:
  - `regulator` — SEBI / RBI / CCI / SFIO / ED / IT / customs orders, show-cause notices
  - `court` — civil / criminal / NCLT / NCLAT / HC / SC
  - `penalty` — fines, consent orders, settlements, disgorgement
  - `tax` — income tax / GST / customs / ITAT disputes; contingent liabilities
  - `defaulter` — wilful defaulter listing, NPA classification
  - `governance` — insider trading, related-party scrutiny, fraud allegations, whistleblower complaints
  - `ipr` — IP / trademark / patent infringement
  - `arbitration` — domestic / international commercial arbitration
  - `other`
- `summary` — concrete details (case number, court, penalty amount, year)
- `published` — year or YYYY-MM-DD when stated
- `confidence` — high / medium / low (set to `low` for any "similar-name confusion" risk)
- `source_links`

**Output model**: `LegalBlock { cases[] }`

---

### Section 6 — Promoter Investments / Cross-holdings

| Aspect | Detail |
|--------|--------|
| **Sources** | Tavily (multi-angle group / related-party / subsidiary search) |
| **Fetch method** | Four queries fanned out in parallel → LLM extraction |
| **Code path** | `_fetch_investments()` |
| **Disclaimer** | MCA21 cross-stake feed is paid and not used — this is a best-effort extraction from public sources |

**Tavily search queries used:**
```
1) "{name} {symbol} subsidiary subsidiaries joint venture JV step-down associate group companies"
2) "{name} {symbol} \"related party\" cross-holding promoter holding pattern shareholders disclosure annual report"
3) "{name} {symbol} group companies sister concern listed associate company NSE BSE stake holding"
4) "{name} {symbol} strategic investment stake equity partner acquired merger amalgamation portfolio company"
```

**Entity status + holding-type disambiguation (v3):** the previous extraction was returning CMC Ltd as an active TCS subsidiary (it merged into TCS in 2015) and Vistara as an active group company (it merged into Air India in 2024), plus mis-attributing Tata AIG / Tata Hitachi / Tata Starbucks to TCS when those are held by Tata Sons. The new schema adds:
- `holding_type` — `direct_subsidiary` / `joint_venture` / `associate` / `promoter_group` / `cross_holding` / `other`. Promoter-group holdings (Tata Sons → Tata AIG / Tata Hitachi / Tata Starbucks) render in a separate table titled *"Promoter Group / Related-Party Entities"* with the disclaimer that they do NOT appear on the listed entity's books.
- `entity_status` — `active` / `merged` / `dissolved` / `divested` / `unknown`. The renderer shows a warning banner at the top of the table when any entry is not active. Merged/dissolved entities are forced to `listed=false` so the yfinance performance lookup doesn't fire against a delisted ticker.
- `status_detail` — explanatory note ("Merged into TCS in 2015")
- `last_verified` — most recent year the holding was confirmed in a snippet
- `source_tag`
- A curated **known-stale list** (CMC, Vistara, Tata Sky, Fortis Healthcare) overrides the LLM as a safety net — extend `_KNOWN_STALE_ENTITIES` in [fundamental_analyzer.py](utils/fundamental_analyzer.py) as new merger-stale entries get reported.

**What is fetched per investment entry:**
- `investor_name` — the parent (for subsidiaries / JVs / associates) or the director / promoter (for personal investments). The relationship is appended in parentheses, e.g. `"Tata Sons (subsidiary)"`.
- `company_name` — the held entity
- `holding_type`, `entity_status`, `status_detail`, `last_verified` — see above
- `stake_percent` — numeric % when stated, else null
- `listed` — boolean (does it appear to trade on NSE/BSE)
- `ticker` — NSE ticker (e.g. `MRPL.NS`, `HPCL.NS`) when listed
- `investment_value` — Rs / Cr / % figure when stated
- `relationship` — subsidiary / jv / associate / cross-holding / other (legacy)
- `source_links`

**Output model**: `InvestmentsBlock { investments[], performance[] }` (performance is populated by §7).

---

### Section 7 — Portfolio Company Performance

| Aspect | Detail |
|--------|--------|
| **Source** | [Yahoo Finance via `yfinance`](https://pypi.org/project/yfinance/) |
| **Fetch method** | For every entry from §6 that is `listed=true` and has a ticker, fan out a parallel `yfinance.Ticker(...)` call (up to 6 concurrent) |
| **Code path** | `_portfolio_performance_via_yfinance()` |

**What is fetched per portfolio company:**
- `company_name` — from yfinance `info.longName` / `shortName`
- `ticker`
- `last_price` — most recent close
- `return_1y_pct` — 1-year price return %
- `return_3y_pct` — 3-year price return %
- `revenue_trend` — `growing` / `flat` / `declining` (computed from yfinance `tk.financials` total revenue)

**Output model**: appended to `InvestmentsBlock.performance[]`.

---

### Section 8 — Promoter Pledge / Loans Against Shares

| Aspect | Detail |
|--------|--------|
| **Sources** | (a) screener.in shareholding-pattern `Pledged` row (when available), (b) screener.in Pros / Cons analysis sentence, (c) NSE SAST / PIT pledge filings API (`/api/corporates-pit`, Annex 7(2)/7(3)) |
| **Fetch method** | Re-uses the screener.in soup cached in §1 (no extra HTTP), then augments with the NSE official API |
| **Code path** | `_fetch_pledge()` + helpers `_extract_pledge_trend()`, `_extract_pledge_from_analysis()`, `_augment_with_nse_pledge()` |

**Three-stage resolution priority:**

1. **`Pledged` row in shareholding table** — gives a quarterly time-series (rare; screener.in only exposes this for a small subset of tickers)
2. **Pros / Cons analysis sentence** — regex on phrasings such as *"Promoters have pledged 44.7% of their holding."* (canonical public-page source for pledge-heavy tickers)
3. **NSE SAST/PIT filings** — authoritative exchange disclosures, always fetched in parallel with the screener.in pass

**Disambiguating screener-silent stocks (Case D):** when neither the shareholding row nor the Pros/Cons sentence mentions pledge but NSE returns historical SAST/PIT filings, the analyzer computes
`net_pledged_shares = sum(Pledge Creation) − sum(Revokation)` across all filings.
* `net ≤ 0` → historical pledges all revoked (e.g. TCS has 2 creations + 6 revocations 2016–2021) → `current_percent = 0`, `risk = low`, with the filings still visible for audit.
* `net > 0` → open pledges screener.in missed → `current_percent = None`, `risk = unknown`, with a warning surfacing the net share count.

**What is fetched:**

From screener.in:
- `current_percent` — latest pledged %
- `trend[]` — list of `{quarter, percent_pledged}` points (up to 12 quarters; flat-line at 0% synthesised when the row is missing but the stock is clearly clean)
- `risk_level` — derived: low (≤5%), medium (≤25%), high (≤50%), critical (>50%), unknown

From NSE `/api/corporates-pit`:
Per pledge filing event (`PledgeEvent`):
- `date` — event date
- `intimation_date` — exchange filing date
- `acquirer` — pledging entity / counter-party
- `category` — promoter / employee / etc.
- `transaction_type` — Pledge / Sell / etc.
- `mode` — Pledge Creation / Pledge Release / Pledge Invocation
- `shares` — exact share count
- `value` — rupee value
- `before_pct` / `after_pct` — promoter holding % before & after
- `xbrl_url` — link to the raw XBRL filing

**Special case — government-owned stocks** (PSUs / public-sector banks / oil & gas / defence): detected via the shareholding-pattern `Government` or `President of India` row exceeding 5%. Pledge is structurally inapplicable (sovereign promoters cannot pledge shares as collateral) → `current_percent = 0`, `risk_level = low`, with a 12-quarter flat-line trend.

**Output model**: `PledgeBlock { current_percent, risk_level, trend[], events[] }`

---

## 4. Orchestration & wall-clock budget

| Constant | Value | Purpose |
|----------|-------|---------|
| `_MAX_PARALLEL_FETCHERS` | 8 | Worker threads for the section fan-out |
| `_TAVILY_TIMEOUT` | 15s | Per Tavily HTTP call |
| `_FETCH_TIMEOUT` | 15s | Per direct webpage scrape |
| `_LLM_MAX_TOKENS` | 1200 (default) | Cap on LLM JSON output |
| `_LLM_HTTP_TIMEOUT_SEC` | 60s | Per LLM call |
| `_SECTION_TIMEOUT_SEC` | 90s | Hard ceiling per section before falling back to empty block |
| `_DIRECTOR_WAIT_SEC` | 15s | Max wait for Directors before dispatching Political / Legal |

A fresh run typically completes in **60–90 seconds**. A cached run is returned in
under 1 second.

---

## 5. Caching & persistence

- **In-process cache** — the screener.in company page soup is cached for 5
  minutes (per symbol) and shared between §1 Financials and §8 Pledge.
- **Database cache** — every completed run is written to the `stock_fundamentals`
  PostgreSQL table (Alembic migration `0004`). `analyze_fundamentals(...)`
  short-circuits and returns the cached payload when one is younger than
  `max_age_hours` (default 24h). Pass `force_refresh=True` to bypass.
- **Cache versioning** — controlled by the module-level constant
  `ANALYSIS_VERSION = "v2"`. Bumping this string invalidates all older
  cached snapshots so the next call to a stock re-runs the full pipeline.

---

## 6. LLM & API dependencies (configured via `.env`)

| Variable | Purpose |
|----------|---------|
| `TAVILY_API_KEY` | Web search across §2–§6 (used by `_tavily_search` / `_tavily_search_many`) |
| `OPENROUTER_API_KEY`, `OPENROUTER_BASE_URL` | LLM extraction in §2, §3, §4, §5, §6 (via `utils/model_config.guarded_llm_call`) |
| `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD` | PostgreSQL persistence |

NSE endpoints (`/api/corporate-announcements`, `/api/corporates-pit`) are public
and need no API key, but they are served behind Akamai — `utils/nse_client.py`
handles the session warm-up and User-Agent dance.

---

## 7. Failure handling — design contract

Every sub-fetcher is wrapped in `_run_section()` which:

1. Logs section start + completion time with `[FA HH:MM:SS.mmm]` prefix.
2. Catches *any* unhandled exception, logs it, and returns `None` so the
   orchestrator can fall back to an empty section default.
3. The renderer (`fundamental_renderer.py`) reads each section's
   `SectionStatus.available` flag — sections marked unavailable render an
   "⚠️ Not available — {notes}" banner instead of an empty card.

**Net effect**: one section failing (e.g. Tavily quota exhausted, LLM down,
screener.in blocking) does NOT break the other seven. The user always gets a
fully-rendered dashboard with the unavailable sections clearly flagged.

---

## 8. UI rendering — `utils/fundamental_renderer.py`

Single public entry point: `render_fundamental_analysis(result)`.
Renders into the currently-active Streamlit container. Each of the eight
sections is rendered by a dedicated `_render_*` helper, including:

- Confidence badges (green / amber / grey) per section
- Plotly charts for financials and pledge time-series
- Coloured category / sentiment badges in News, Political, Legal sections
- Source-link expanders so the client can click through to every primary
  document used
- Hot-reload tolerance — if Streamlit reloads the module mid-session, the
  renderer transparently re-validates a cached `FundamentalAnalysis` from
  `st.session_state` rather than forcing a re-fetch.

---

## 9. Calling the pipeline from code

```python
from utils.fundamental_analyzer import analyze_fundamentals, load_cached_fundamentals
from utils.fundamental_renderer import render_fundamental_analysis

# Fresh run (or cache hit < 24h old):
result = analyze_fundamentals("TCS.NS", "Tata Consultancy Services")
render_fundamental_analysis(result)

# Force a refresh (skip cache):
result = analyze_fundamentals("TCS.NS", "Tata Consultancy Services", force_refresh=True)

# Cache-only lookup (never triggers a fresh fetch):
cached = load_cached_fundamentals("TCS.NS", max_age_hours=24)
if cached:
    render_fundamental_analysis(cached)
```

---

## 10. Summary — source matrix

| Section | screener.in | Tavily | LLM (OpenRouter) | NSE API | yfinance |
|---------|:----------:|:------:|:----------------:|:-------:|:--------:|
| 1. Financials | ✓ | | | | |
| 2. Directors | | ✓ | ✓ | | |
| 3. Political | | ✓ | ✓ | | |
| 4. News | | ✓ | ✓ | ✓ | |
| 5. Legal | | ✓ | ✓ | | |
| 6. Investments | | ✓ | ✓ | | |
| 7. Portfolio Performance | | | | | ✓ |
| 8. Pledge | ✓ | | | ✓ | |
