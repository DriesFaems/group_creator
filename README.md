## Team Builder – Objective‑Aware Grouping from CVs

This repository contains a Streamlit app and a companion notebook that:
- Extract structured profiles from free‑form CV text using OpenAI
- Compute compatibility between participants
- Build teams that respect minimum/maximum sizes and ensure every person is assigned exactly once
- Generate concise per‑team explanations and suggested directions


## What you can do with it

- Upload an .xlsx/.xls/.csv with columns `Name`, `Email`, `CV`
- Set your course objective and preferred compatibility strategy
- Choose min/max team size and an optional random seed
- Download a mail‑merge‑ready CSV with team assignments, explanations, and three suggested directions


## Quick start

### Prerequisites
- Python 3.10+ (tested on 3.12)
- An OpenAI API key

### Install dependencies
You can install directly:
```
pip install streamlit openai numpy pandas
```

### Provide your OpenAI key
Choose one of the following:
- Environment variable (new terminal required to pick up):
```
setx OPENAI_API_KEY "sk-..."
```
- Streamlit secrets (create `.streamlit/secrets.toml`):
```
OPENAI_API_KEY = "sk-..."
```

### Run the app
```
streamlit run streamlit_app.py
```


## Data requirements

Your input file must contain:
- `Name`: participant full name
- `Email`: contact address
- `CV`: free‑form text (can be long; the app trims safely)


## End‑to‑end pipeline (streamlit_app.py)

### 1) Profile extraction (LLM)
- For each row, the app prompts an OpenAI chat model to return JSON only, with fields:
  - `summary` (≤ ~80 words)
  - `top_skills` (list)
  - `interests` (list)
  - `skill_tags` (short, lowercase tags; used for diversity)
- Invalid JSON responses are caught; the UI shows a warning and falls back to empty fields for that person.

### 2) Embeddings and matrices
- Creates a compact text per student: summary + skills + interests + tags
- Uses `text-embedding-3-small` to embed all texts
- Builds two matrices:
  - Cosine similarity (NxN)
  - Jaccard diversity over `skill_tags` (NxN), measuring complementarity

### 3) Compatibility scoring strategy
- Three selectable strategies:
  - Balanced: 0.5 × similarity + 0.5 × diversity
  - Similarity only
  - Complementarity only
- For each student, compute a ranked list (top K=5) of other indices by compatibility.

### 4) Team assignment (strict min/max + single membership)
- Enforces both min and max sizes and ensures everyone is placed exactly once.
- Steps:
  1. Determine a feasible number of teams given `N`, `min_size`, `max_size`.
  2. Compute target team sizes that sum to `N` and respect the size bounds.
  3. Order students by “difficulty”: lower average similarity first.
  4. Greedily place each student into a team with remaining capacity that maximizes sum of similarities to current members (tie‑break: smaller team first).
  5. Final balancing step ensures targets are met and no duplicates/missing remain.

### 5) Per‑team explanation (LLM)
- Prompts an OpenAI chat model with minimal member profiles to return JSON:
  - `group_explanation` (concise rationale)
  - `suggested_directions` (exactly three)

### 6) Output
- The app displays a table and offers a CSV download with columns:
  - `Team`, `Name`, `Email`, `Team Members (names)`, `Group Explanation`, `Suggested Direction 1..3`


## Models and configuration

- Default models can be overridden via environment variables:
  - `TEXT_MODEL` (default: `gpt-4o-mini`)
  - `EMBEDDING_MODEL` (default: `text-embedding-3-small`)
- Sidebar controls:
  - Objective text, strategy, min/max team size, random seed


## Notebook extras (code matching groups.ipynb)

The notebook includes a related, earlier pipeline for:
- Parsing LinkedIn‑like profile text into structured JSON
- Computing embedding‑based nearest matches
- Forming groups and mapping each person to a team
- Generating per‑person personalized summaries (expertise, pain points, skills, team members)


## Troubleshooting

- “No module named `openai`”: install `openai` in the same Python environment running Streamlit.
- Invalid JSON from the LLM: the app catches errors and continues; you can re‑run with a different model/temperature.
- Rate limits/costs: profile extraction and explanations both call an LLM; embeddings also incur cost. Consider batching or smaller cohorts.
- TQDM/IProgress warnings in notebooks are harmless for the app.


## Security and privacy

- API keys should be kept private. Prefer Streamlit secrets in production demos.
- Uploaded files and prompts may contain personal data; handle according to your organization’s policies.


## License

This project is provided as‑is for educational and internal use. Adapt as needed for your course or program.


