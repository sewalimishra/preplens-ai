# PrepLens

**Generative AI exam-prep assistant (LLM + RAG).** Type a UPSC / UPPCS topic and get a source-cited brief with core facts, a causal explanation, exam **tricks**, common **traps**, and a self-test, built only from material you load into it.

> Status: working prototype. Add a demo link and screenshots here once deployed.

## Why this exists

Aspirants rarely fail a question because they never saw the topic. They fail because of how the question is framed: "only", "always", a citizen-versus-person distinction, a look-alike article. Most chatbots summarise a topic; PrepLens is built to expose those traps, and to refuse to guess when it has no source.

## What you get for a topic

| Section | Content |
|---|---|
| Core facts | One checkable statement each, with the source excerpts that support it |
| Concept explanation | The "why": purpose, cause and effect, written for the selected exam mode |
| Tricks | Elimination rules and memory aids |
| Traps | The tempting wrong statement, and why it fails |
| Self-test | 5 MCQs with explanations and the trap option called out |
| Sources | The retrieved excerpts with similarity scores |

Three modes change the output: **UPSC Prelims** (fine detail, statement-style MCQs), **UPSC Mains** (analysis and linkages), **UPPCS** (direct recall).

## How it works

```mermaid
flowchart LR
    A[Source documents<br/>md / txt / pdf] -->|chunk + embed| B[(ChromaDB<br/>vector store)]
    C[Topic + exam mode] --> D[Retrieve top-k chunks<br/>filter by exam, min similarity]
    B --> D
    D -->|no chunk passes| X[["Not covered"<br/>no LLM call]]
    D --> E[LLM call 1<br/>grounded brief, cited JSON]
    E --> F[Citation check in code<br/>drop anything uncited]
    F --> G[LLM call 2<br/>tricks, traps, MCQs]
    G --> H[Citation check again]
    H --> I[FastAPI / Streamlit]
```

Design choices:

- **Retrieval first.** The model only sees excerpts that matched the topic, each labelled `[S1]`, `[S2]`...
- **Grounding prompt.** The model is told to use only the excerpts and to cite labels for every fact.
- **Code checks the model.** Every cited label is verified against what was actually retrieved. Uncited or mis-cited facts, traps and questions are dropped, and the counts are reported in `diagnostics`.
- **"Not covered" instead of guessing.** If nothing clears the similarity threshold, no LLM call is made.
- **Two chained prompts.** Traps are generated from the already-verified brief and the same excerpts, so each stage has one job and its own JSON schema.
- **Invalid JSON is retried once**, with the validation error fed back to the model.
- **Prompts are versioned** in `preplens/prompts/v1/`, `v2/`, ... and scored against the same test set.
- **Prompt-injection hygiene.** Source text and the topic are treated as data, not instructions, and the topic is length-limited.

## Tech stack

Python 3.11+, FastAPI, Pydantic, ChromaDB (cosine similarity), Claude API (Anthropic SDK), PyMuPDF, Streamlit, pytest, Docker, GitHub Actions.

## Quick start

```bash
git clone https://github.com/<your-username>/preplens-ai.git
cd preplens-ai
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt                     # add requirements-ui.txt for the Streamlit UI

cp .env.example .env                                    # then put your ANTHROPIC_API_KEY in .env

python -m preplens.ingest data/raw --reset              # load the sample note (first run downloads a small embedding model)
uvicorn preplens.api:app --reload                       # API docs at http://localhost:8000/docs
streamlit run app.py                                    # optional UI
```

Try it:

```bash
curl -X POST http://localhost:8000/brief \
  -H "Content-Type: application/json" \
  -d '{"topic": "Article 32 writs", "mode": "UPSC_PRELIMS"}'
```

### Add your own sources

See [`data/raw/README.md`](data/raw/README.md). Use official or public material (NCERT, the Constitution, PIB, Economic Survey, previous year papers) or your own notes. Do not commit copyrighted PDFs.

### Docker

```bash
docker compose up --build
docker compose run --rm api python -m preplens.ingest data/raw --reset
```

## Tests

```bash
pytest -q
```

The suite runs offline with a fake LLM, a fake retriever and a hash-based embedding stand-in: no API key and no model download needed. It covers chunking, metadata parsing, retrieval thresholds and exam filtering, the citation-dropping logic, JSON retry behaviour, the "not covered" path, the API contract, and the evaluation scoring.

## Evaluation

```bash
python -m eval.run_eval --prompt-version v1
```

Measures coverage decisions (does it say "not covered" when it should), JSON validity on the first try, citation validity, keyword recall, tokens and cost. It also writes a CSV to rate **trap quality** and **factual correctness** by hand, because those cannot be trusted to an automatic check.

Results (fill in only with numbers you measured; add a row per prompt version):

| Prompt | Model | Topics | Coverage decisions | JSON first try | Keyword recall | Valid citations | Avg tokens (in / out) | Avg cost |
|---|---|---|---|---|---|---|---|---|
| v1 | | | | | | | | |

## Limitations (read before relying on it)

- It is only as accurate as the sources loaded. Verify facts against standard books before the exam.
- Keyword recall is a proxy. Real factual accuracy and trap quality were checked by hand only on the topics listed in the review CSV.
- Retrieval quality depends on the embedding model, chunk size and similarity threshold. The defaults are starting points to tune with the evaluation script.
- Current-affairs material goes stale; each chunk can carry a date (`date:` in the file header).
- The bundled sample note covers Fundamental Rights only.

## Project layout

```
preplens/            package: config, schemas, llm, retriever, ingest, pipeline, api
preplens/prompts/    versioned prompts (v1/ ...), including per-mode guidance
eval/                test topics, evaluation runner
tests/               offline test suite
data/raw/            source documents (only the sample note is tracked)
app.py               Streamlit UI
Dockerfile, docker-compose.yml, .github/workflows/ci.yml
```

## Roadmap

- Hybrid search (keyword + vector) and a reranking step
- More subjects and a larger evaluation set
- Previous-year-question pattern module from verified PYQ data
- User feedback loop ("this trap was wrong") feeding back into evaluation
- Deployment on AWS (container on ECS or EC2, secrets in Secrets Manager, CloudWatch logs and a billing alarm)

## License

MIT. See [LICENSE](LICENSE).
