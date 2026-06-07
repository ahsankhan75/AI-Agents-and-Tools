# AI Agents & Tools

A hands-on exploration of **agentic AI design patterns** built with [LangChain](https://python.langchain.com/) and [LangGraph](https://langchain-ai.github.io/langgraph/). This project progresses from foundational concepts (stateful workflows, tool calling, multi-agent collaboration) to a full **automated fact-checking pipeline**, ending with an empirical comparison of three verification strategies on real-world claims.

The entire implementation lives in a single Jupyter notebook (`AI_Agents.ipynb`) alongside a curated claims dataset (`claims.csv`).

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [What You Will Learn](#what-you-will-learn)
3. [Repository Structure](#repository-structure)
4. [How to Navigate the Codebase](#how-to-navigate-the-codebase)
5. [Theoretical Foundations](#theoretical-foundations)
6. [Section-by-Section Walkthrough](#section-by-section-walkthrough)
7. [Empirical Results](#empirical-results)
8. [Setup & Installation](#setup--installation)
9. [Running the Notebook](#running-the-notebook)
10. [API Keys & Environment Variables](#api-keys--environment-variables)
11. [Design Decisions & Trade-offs](#design-decisions--trade-offs)
12. [Dependencies](#dependencies)
13. [Limitations & Future Work](#limitations--future-work)

---

## Project Overview

Modern LLM applications rarely rely on a single prompt-and-response call. Instead, they orchestrate **agents** — systems that can plan, use tools, reflect on their output, collaborate with other agents, and loop until a task is complete.

This project implements four progressively advanced agent architectures:

| Section | Pattern | Application |
|---------|---------|-------------|
| **1** | Reflection (LangGraph) | Iteratively generate and refine Python code via self-critique |
| **2** | Tool Calling (LangChain) | Multi-tool travel planning agent |
| **3** | Multi-Agent Collaboration (LangGraph) | Adversarial fact-checking crew with live web search |
| **4** | Comparative Evaluation | Benchmark three fact-checking methods on `claims.csv` |

The capstone is a **multi-agent fact-checking crew** that mirrors how professional fact-checking organizations operate: one researcher finds supporting evidence, a devil's advocate finds counter-evidence, a lead verifier synthesizes both sides, and a report writer produces a polished output. Section 4 then asks the research question: *Does this complexity actually improve accuracy?*

---

## What You Will Learn

- How to model agent workflows as **directed graphs** with shared state (LangGraph)
- The **reflection pattern**: generate → critique → revise loops for self-improvement
- How to equip LLMs with **tools** via the `@tool` decorator and `create_agent`
- How to build **multi-agent systems** with specialized roles and conditional routing
- How to integrate **live web search** (Tavily) into agent pipelines
- How to **empirically evaluate** agent complexity against simpler baselines

---

## Repository Structure

```
AI Agents & Tools/
├── AI_Agents.ipynb      # Main notebook — all code, theory, and outputs
├── claims.csv           # Fact-checked claims dataset (51 rows)
├── README.md            # This file
├── requirements.txt     # Python dependencies
└── .gitignore           # Excludes secrets and local artifacts
```

There are no nested packages or microservices. Everything is intentionally contained in one notebook so a visitor can read top-to-bottom and see the full learning arc.

---

## How to Navigate the Codebase

### For a first-time visitor

1. **Start here** (`README.md`) for context and theory.
2. **Open `AI_Agents.ipynb`** in Jupyter, VS Code, or Google Colab.
3. **Run cells sequentially** from top to bottom. Later sections depend on imports and LLM setup from earlier cells.
4. **Refer to `claims.csv`** when you reach Section 4 — it is loaded automatically by the notebook.

### Notebook map (cell groups)

The notebook is organized into clearly labeled markdown headers. Use these as anchors when scrolling:

| Location in Notebook | What to Look For |
|---------------------|------------------|
| **Top — Imports & LLM Setup** | Shared imports, LLM provider configuration (`ChatGoogleGenerativeAI`, with commented alternatives for Groq, Mistral, Gemini) |
| **Section 1, Part 1** | Beginner LangGraph tutorial: Poet → Translator linear workflow |
| **Section 1, Part 2** | Reflection agent: Hacker News scraper with generate → reflect → revise loop |
| **Section 2, Part 1** | Tool calling tutorial: calculator agent with `multiply` tool |
| **Section 2, Part 2** | Travel agent with three mock tools (flights, weather, events) |
| **Section 3** | Multi-agent fact-checking crew (4 nodes + conditional loop) |
| **Section 4** | Comparative evaluation: zero-shot vs. search vs. crew on 10 claims |

### Key functions and classes to search for

If you are browsing the notebook source directly, search for these identifiers:

| Symbol | Section | Purpose |
|--------|---------|---------|
| `PoemWorkflowState` | 1 | TypedDict for the beginner linear graph |
| `poet_node`, `translator_node` | 1 | Simple two-node LangGraph demo |
| `GraphState` | 1 | State for the reflection agent (`task`, `code`, `critiques`, `revisions`) |
| `generation_node`, `reflection_node` | 1 | Generator and critic nodes |
| `should_continue` | 1 | Conditional edge: stop after 2 revisions |
| `multiply` | 2 | Example `@tool` for calculator agent |
| `get_flight_info`, `get_weather_forecast`, `search_city_events` | 2 | Mock travel planning tools |
| `FactCheckCrewState` | 3 | State for the multi-agent fact-checking crew |
| `supporting_evidence_node`, `devils_advocate_node` | 3 | Pro and con research agents |
| `lead_verifier_node`, `report_writer_node` | 3 | Synthesis and reporting agents |
| `should_continue_verification` | 3 | Conditional edge: loop on `NEEDS_MORE_INFO` |
| `verify_claim_zero_shot` | 4 | Baseline: LLM only, no tools |
| `verify_claim_with_search` | 4 | RAG-style: single agent + Tavily search |
| `verify_claim_with_crew` | 4 | Full multi-agent crew, verdict translation |

### Dataset: `claims.csv`

| Column | Description |
|--------|-------------|
| `claim` | The statement to verify (may be in English, Turkish, Portuguese, etc.) |
| `claimant` | Who made or spread the claim |
| `claim date` | When the claim was recorded |
| `text review` | Ground truth label (`True` = claim is accurate, `False` = inaccurate) |
| `title` | Fact-check article title |
| `language` | ISO language code (`en`, `tr`, `pt`, `es`, `it`, `ml`, etc.) |

The notebook samples the **first 10 rows** for evaluation to manage API costs and runtime. The full file contains **51 multilingual claims** sourced from professional fact-checking contexts.

---

## Theoretical Foundations

### 1. Agentic AI vs. Plain LLM Calls

A standard LLM call is **stateless**: input → output. Agentic systems add:

- **Memory / State** — information persists and accumulates across steps
- **Tools** — the ability to act on the external world (APIs, search, code execution)
- **Control flow** — branching, looping, and termination conditions
- **Specialization** — multiple agents with distinct roles

These properties let agents handle tasks that are too complex, too dynamic, or too open-ended for a single prompt.

### 2. LangGraph: Workflows as Graphs

LangGraph models agent workflows as **directed graphs** where:

- **Nodes** are Python functions (agents or utilities)
- **Edges** define execution order
- **State** is a shared `TypedDict` passed between nodes
- **Conditional edges** route based on runtime logic (e.g., "continue looping" vs. "stop")

This is analogous to a flowchart, but executable and LLM-powered.

```
Linear workflow (Section 1, Part 1):

  [Poet] ──→ [Translator] ──→ END

Cyclical workflow (Section 1, Part 2):

  [Generator] ──→ [Reflector] ──→ {revisions < 2?}
                        ↑                  │
                        └──── yes ─────────┘
                                         no → END
```

### 3. The Reflection Pattern

Inspired by human writing and coding workflows, the **reflection pattern** separates generation from evaluation:

1. **Generate** — produce an initial artifact (code, text, plan)
2. **Reflect** — a critic agent reviews the artifact against quality criteria
3. **Revise** — the generator incorporates feedback
4. **Repeat** until a stopping condition is met

This implements a lightweight form of **self-correction** without fine-tuning the model. In Section 1, a "Senior Python Developer" critiques generated scraper code for bugs, efficiency, and PEP 8 compliance across up to 2 revision cycles.

### 4. Tool Calling (Function Calling)

LLMs have a **knowledge cutoff** and no direct access to live data. **Tool calling** bridges this gap:

1. Define Python functions with clear docstrings
2. Decorate them with `@tool` so the LLM understands their signature and purpose
3. The agent **decides** which tool to invoke based on the user query
4. Tool results are fed back into the conversation for a final answer

This is the foundation of **Retrieval-Augmented Generation (RAG)** when the tool is a search engine.

### 5. Multi-Agent Collaboration

Complex tasks benefit from **role specialization**:

| Agent | Role | Bias |
|-------|------|------|
| Supporting Evidence | Find credible sources that confirm the claim | Confirmation-seeking |
| Devil's Advocate | Find sources that contradict or debunk the claim | Skepticism |
| Lead Verifier | Weigh both sides, output structured verdict | Neutral |
| Report Writer | Produce human-readable fact-check report | Journalistic |

This **adversarial design** reduces single-agent confirmation bias — a known failure mode where one agent finds only supporting evidence and declares a claim true.

### 6. Conditional Loops & Epistemic Humility

When the lead verifier cannot reach a confident conclusion, it returns `NEEDS_MORE_INFO` rather than guessing. The graph loops back for another research round (up to 2 iterations). This implements **epistemic humility** — acknowledging uncertainty instead of forcing a binary verdict.

---

## Section-by-Section Walkthrough

### Section 1: The Reflection Pattern with LangGraph

#### Part 1 — Beginner Linear Workflow

**Theory applied:** Introduces LangGraph's three primitives (State, Nodes, Edges) with a simple Poet → Translator pipeline. The state object (`PoemWorkflowState`) holds `poem` and `translated_poem`. Each node reads from and writes to shared state.

**Personalization:** The poet node generates stanzas from Allama Iqbal's *Jawab-e-Shikwa* in Urdu, and the translator node renders them in English — demonstrating cross-lingual multi-agent chaining.

#### Part 2 — Reflection Agent (Hacker News Scraper)

**Theory applied:** Builds a cyclical graph:

```
GraphState:
  task, code, critiques, revisions

Flow:
  generator → reflector → should_continue?
    ↑                           │
    └── "continue" ─────────────┘
    "end" → END
```

**Implementation highlights:**
- `generation_node`: On first pass, generates code from the task prompt. On subsequent passes, revises code using accumulated critiques.
- `reflection_node`: Acts as a Senior Python Developer reviewing for bugs, efficiency, and style.
- `should_continue`: Terminates after 2 revisions to control cost and prevent infinite loops.

**Observed output:** The agent produced a robust Hacker News scraper using `requests`, `BeautifulSoup`, and `lxml`, with error handling for HTTP failures and graceful fallbacks — improved across revision cycles based on critique feedback.

---

### Section 2: Tool Calling with LangChain

#### Part 1 — Calculator Agent

**Theory applied:** Minimal tool-calling example with a single `@tool`-decorated `multiply` function. Uses `create_agent(model, tools, system_prompt)` — the modern LangChain agent API.

#### Part 2 — Multi-Tool Travel Agent

**Theory applied:** Demonstrates **multi-tool orchestration** — the agent must decide which tools to call and in what order based on a compound user query.

**Tools implemented:**
- `get_flight_info(origin, destination, month)` — mock flight data as JSON
- `get_weather_forecast(city, month)` — mock weather data
- `search_city_events(city, month)` — mock local events

**Test query:** *"Help me plan a trip to Tel Aviv from Tehran for this June..."*

The agent autonomously invoked all three tools and synthesized a structured travel briefing with flights, weather, and events.

---

### Section 3: Advanced Multi-Agent Fact-Checking Crew

**Theory applied:** Combines LangGraph orchestration, tool calling (Tavily web search), and multi-agent role specialization into a production-style fact-checking pipeline.

#### Architecture

```
                    ┌─────────────────────┐
                    │ supporting_evidence │  (searches for PRO evidence)
                    └──────────┬──────────┘
                               ↓
                    ┌─────────────────────┐
                    │  devils_advocate    │  (searches for CON evidence)
                    └──────────┬──────────┘
                               ↓
                    ┌─────────────────────┐
                    │   lead_verifier     │  (JSON verdict: CONFIRMED /
                    └──────────┬──────────┘   CONTRADICTED / NEEDS_MORE_INFO)
                               ↓
                    ┌──────────┴──────────┐
                    │ should_continue_    │
                    │   verification      │
                    └──────────┬──────────┘
              NEEDS_MORE_INFO  │           CONFIRMED / CONTRADICTED
              (revision < 2)   │                    │
                    ↓          │                    ↓
         (loop to supporting)  │         ┌─────────────────┐
                               │         │  report_writer  │
                               │         └────────┬────────┘
                               │                  ↓
                               │                 END
```

#### State schema (`FactCheckCrewState`)

| Field | Type | Description |
|-------|------|-------------|
| `claim` | `str` | The claim under investigation |
| `revision_number` | `int` | Research loop counter |
| `supporting_evidence` | `str` | Output from the pro-research agent |
| `counter_evidence` | `str` | Output from the devil's advocate |
| `verified_analysis` | `str` | Lead verifier's synthesis |
| `final_verdict` | `str` | `CONFIRMED`, `CONTRADICTED`, or `NEEDS_MORE_INFO` |
| `final_report` | `str` | Polished journalist-style report |

#### Example run

**Claim:** *"Pakistan gained independence in 1947."*

**Verdict:** `CONFIRMED`

The crew produced a detailed report citing the Indian Independence Act 1947, August 14 formal establishment, and contextual nuance about post-partition challenges — demonstrating balanced, evidence-based reasoning.

---

### Section 4: Comparative Study of Fact-Checking Agents

**Research question:** How much does agentic complexity improve fact-checking accuracy?

Three methods are evaluated on the same 10 claims:

| Method | Architecture | Tools | Output |
|--------|-------------|-------|--------|
| **Zero-Shot LLM** | Single prompt → LLM | None | `true` / `false` |
| **Simple Search Agent** | Single agent + Tavily | Web search | `true` / `false` |
| **Multi-Agent Crew** | 4-agent LangGraph pipeline | Web search (×2) | `true` / `false` / `other` |

The crew's complex verdicts are mapped for evaluation:
- `CONFIRMED` → `true`
- `CONTRADICTED` → `false`
- `NEEDS_MORE_INFO` → `other` (uncertain)

---

## Empirical Results

Evaluated on the first 10 claims from `claims.csv`:

| Method | Accuracy |
|--------|----------|
| Zero-Shot LLM | **80.00%** |
| Simple Search Agent | **80.00%** |
| Multi-Agent Crew | **90.00%** |

### Analysis

1. **Best performer:** The multi-agent crew achieved the highest accuracy. Its single "incorrect" result was an `other` (uncertain) verdict — a deliberate abstention rather than a wrong classification.

2. **Zero-shot vs. search parity:** Both baseline methods scored identically. This was somewhat surprising given that the search agent has access to live web data. Likely explanations:
   - Most claims in the sample refer to events predating the model's knowledge cutoff (January 2025 for Gemini Flash)
   - The zero-shot model already had sufficient parametric knowledge for these claims
   - API rate limiting during evaluation may have degraded search agent performance on some claims

3. **Social welfare of uncertainty:** From a societal perspective, a fact-checker that says *"I don't know"* is preferable to one that forces a confident but incorrect verdict. Misinformation propagation through false fact-checks can be more harmful than no verdict at all.

---

## Setup & Installation

### Prerequisites

- Python 3.10+
- Jupyter Notebook or VS Code with Jupyter extension
- API keys for at least one LLM provider and Tavily (see below)

### Install dependencies

```bash
git clone https://github.com/<your-username>/AI-Agents-Tools.git
cd "AI Agents & Tools"
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Launch the notebook

```bash
jupyter notebook AI_Agents.ipynb
```

Or open `AI_Agents.ipynb` directly in VS Code / Cursor and run cells interactively.

---

## Running the Notebook

### Recommended execution order

1. **Run the import cell** at the top.
2. **Configure your LLM** in the provider setup cell (uncomment your chosen provider and insert your API key).
3. **Section 1** — Run all cells sequentially. The reflection agent makes several LLM calls per invocation.
4. **Section 2** — Run tool-calling demos. The travel agent requires a model with reliable tool-calling support.
5. **Section 3** — Set your `TAVILY_API_KEY` before running. Each claim triggers multiple web searches.
6. **Section 4** — The full evaluation loop is **slow and API-intensive** (~2 minutes per claim for the crew, plus 60-second delays between crew calls). Budget accordingly.

### Rate limits

Free-tier API limits (especially Gemini Flash at 10 requests/minute) will cause `429 ResourceExhausted` errors. Mitigations:
- Add `time.sleep()` between calls (already implemented for crew evaluation)
- Switch to a paid tier or alternate provider (Groq, Mistral)
- Reduce the sample size in Section 4 (`df[:10]` → `df[:3]`)

---

## API Keys & Environment Variables

All API keys in the repository are intentionally set to empty strings (`""`). **Never commit real keys to Git.**

Before running, configure keys in the notebook cells or via environment variables:

| Variable | Provider | Used In | Get a Key |
|----------|----------|---------|-----------|
| Google AI API key | Gemini (`ChatGoogleGenerativeAI`) | All sections | [Google AI Studio](https://ai.google.dev/) |
| `GROQ_API_KEY` | Groq (`ChatGroq`) | Alternative LLM | [Groq Console](https://console.groq.com/keys) |
| Mistral API key | Mistral (`ChatMistralAI`) | Alternative LLM | [Mistral Docs](https://docs.mistral.ai/) |
| `TAVILY_API_KEY` | Tavily Search | Sections 3 & 4 | [Tavily](https://www.tavily.com/) |

### Example configuration (in notebook)

```python
llm = ChatGoogleGenerativeAI(
    model="gemini-flash-latest",
    api_key=""  # Insert your key here, or use os.environ
)

os.environ["TAVILY_API_KEY"] = ""  # Insert your Tavily key here
```

For local development, you can also use a `.env` file (excluded by `.gitignore`):

```
GOOGLE_API_KEY=your_key_here
TAVILY_API_KEY=your_key_here
GROQ_API_KEY=your_key_here
```

The notebook imports `load_dotenv` — call `load_dotenv()` and read from `os.environ` if you prefer this approach.

---

## Design Decisions & Trade-offs

| Decision | Rationale |
|----------|-----------|
| **Single notebook** | Keeps the learning narrative intact; easy for reviewers to follow the full arc |
| **Gemini Flash as primary LLM** | Strong tool-calling support on free tier; fast inference |
| **Mock tools for travel agent** | Isolates tool-calling logic from external API dependencies |
| **Tavily for live search** | Purpose-built for LLM agents; returns clean, citation-ready snippets |
| **Max 2 revision loops** | Balances quality improvement against API cost and latency |
| **`other` verdict for uncertainty** | Prevents forced binary classifications; ethically safer for fact-checking |
| **10-claim evaluation sample** | Practical given free-tier rate limits; sufficient to demonstrate the pattern |
| **60-second sleep between crew evaluations** | Respects Gemini free-tier rate limits during batch evaluation |

---

## Dependencies

See `requirements.txt` for pinned packages. Core libraries:

| Package | Role |
|---------|------|
| `langchain` | Agent framework, prompts, chains |
| `langgraph` | Stateful graph-based agent orchestration |
| `langchain-google-genai` | Google Gemini integration |
| `langchain-groq` | Groq LLM integration (alternative) |
| `langchain-mistralai` | Mistral LLM integration (alternative) |
| `langchain-tavily` | Tavily search tool integration |
| `pandas` | Dataset loading and evaluation |
| `tqdm` | Progress bars for batch evaluation |
| `python-dotenv` | Environment variable management |

Additional libraries used in generated code examples: `requests`, `beautifulsoup4`, `lxml`.

---

## Limitations & Future Work

- **Sample size:** Evaluation uses only 10 of 51 claims. A full-dataset run would yield more statistically robust conclusions.
- **Rate limit interference:** Free-tier 429 errors during Section 4 may have skewed zero-shot and search results toward default `"false"` fallbacks.
- **Multilingual claims:** The dataset includes Turkish, Portuguese, Spanish, Italian, and Malayalam claims. The agents were not explicitly prompted for cross-lingual handling.
- **No structured output enforcement:** Verdict parsing relies on string matching (`"true" in content`). Structured output (JSON schema) would improve reliability.
- **Cost vs. accuracy:** The crew is ~10× slower and uses significantly more API calls than baselines. A cost-accuracy Pareto analysis would clarify when the complexity is justified.

**Potential extensions:**
- Expand evaluation to the full dataset with proper rate-limit handling
- Add a `.env.example` and CI smoke tests
- Extract Section 3 into a reusable Python module / CLI tool
- Implement confidence scores alongside binary verdicts
- Add human-in-the-loop review for `NEEDS_MORE_INFO` cases

---

## License

This project was completed as an academic assignment exploring agentic AI patterns. Feel free to use it for learning and reference. If you adapt the fact-checking crew for production use, ensure compliance with API terms of service and responsible AI guidelines.

---

## Acknowledgments

- Built with [LangChain](https://python.langchain.com/) and [LangGraph](https://langchain-ai.github.io/langgraph/)
- Web search powered by [Tavily](https://www.tavily.com/)
- Claims dataset derived from professional fact-checking article metadata
- LLM providers: Google Gemini, with support for Groq and Mistral as alternatives
