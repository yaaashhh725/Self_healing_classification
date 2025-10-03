# Self-Healing Sentiment Classification

This project implements an interactive, self-healing sentiment classifier that combines a locally fine-tuned DistilBERT model (IMDB dataset) with a general-purpose LLM “second opinion.” When the local model’s confidence is low, the system consults an LLM and lets the user make the final call. The flow is orchestrated using LangGraph.

Key highlights:

- Local model: DistilBERT fine-tuned on the IMDB movie reviews dataset (binary sentiment: Positive/Negative)
- Adapter format: The fine-tuned weights are stored as a LoRA adapter (PEFT) in `fine_tuned_model/`
- Self-healing pipeline: Low-confidence predictions get a second opinion from an LLM (Gemini), then the user chooses
- Graph-based control flow with LangGraph


## Project structure

- `main.py` — Entry point; builds the LangGraph workflow and runs the interactive loop
- `Finetune_IMDB_sentiment.ipynb` — Notebook to fine-tune DistilBERT on IMDB using LoRA (PEFT)
- `fine_tuned_model/` — Saved tokenizer files and LoRA adapter weights (PEFT)
- `image.png` — Graph visualization of the pipeline
- `self_healing_pipeline.mmd` — Mermaid text output for the graph (exported from the app)
- `pyproject.toml` — Dependencies and project metadata


## The model: DistilBERT fine-tuned on IMDB (LoRA/PEFT)

- Base model: `distilbert-base-uncased`
- Dataset: IMDB movie reviews (50k labeled reviews; binary sentiment)
- Fine-tuning technique: LoRA (via the PEFT library)
- Saved artifacts: `fine_tuned_model/adapter_config.json` and `fine_tuned_model/adapter_model.safetensors` (adapter), plus tokenizer files

Important: the folder `fine_tuned_model/` contains a PEFT LoRA adapter, not a full Hugging Face model. At runtime, the base model (`distilbert-base-uncased`) needs to be loaded and the adapter applied. If you plan to run fully offline, pre-download/cache the base model (or merge and save a full model).


## Workflow overview

The self-healing pipeline is built with LangGraph and follows this flow:

- InferenceNode: Runs the local DistilBERT model to predict sentiment and compute confidence.
- Confidence check (conditional): If confidence ≥ threshold, accept; otherwise, trigger fallback.
- ZeroShotLLMNode: Queries a general LLM (Gemini) for a second opinion (Positive/Negative).
- UserChoiceNode: Presents both the local model result and the LLM suggestion; the user chooses the final label.
- AcceptPredictionNode: Used when confidence is high and the local model is accepted directly.

Graph image: see `image.png` (below) — this is a static snapshot of the workflow.

![Self-Healing Graph](image.png)


## Requirements

- Python 3.13 (see `.python-version` and `pyproject.toml`)
- Dependencies (managed via `uv`):
  - `torch`, `transformers`, `langgraph`, `langchain-google-genai`, `python-dotenv`
  - Optional (recommended if using the LoRA adapter directly): `peft`
- Environment variable for LLM:
  - `GOOGLE_API_KEY` for Gemini via `langchain-google-genai`


## Quickstart (uv)

1. Sync dependencies

```powershell
uv sync
```

2. Set your Google API key through terminal

```powershell
$env:GOOGLE_API_KEY = "YOUR_API_KEY"
```

Or Create a `.env` file and add the key

```
GOOGLE_API_KEY = "YOUR_API_KEY"
```

3. Optional: add PEFT if you plan to load the LoRA adapter directly

```powershell
uv add peft
uv sync
```

4. Run the app

```powershell
uv run python .\main.py
```

Notes:

- First run may download `distilbert-base-uncased` if not cached.
- If you see an error about not finding a model in `fine_tuned_model/`, that directory is an adapter, not a full model. Install `peft` and ensure the loader applies the adapter to the base model, or alternatively merge the adapter into the base model and save a full model.


## Fine-tuning with the notebook

The notebook `Finetune_IMDB_sentiment.ipynb` contains a reproducible workflow for fine-tuning DistilBERT on IMDB with LoRA (PEFT).

High-level steps:

- Open the notebook in VS Code or Jupyter and select your Python environment (Python 3.13).
- Install training dependencies (example):

```powershell
uv add datasets peft accelerate evaluate scikit-learn
```

- Load the IMDB dataset (from `datasets`) and preprocess (tokenize) with DistilBERT tokenizer.
- Configure LoRA via PEFT (rank, alpha, dropout, target modules for DistilBERT attention/FFN).
- Train using Hugging Face `Trainer` or a simple PyTorch loop with `accelerate`.
- Evaluate on the test split (e.g., accuracy, F1).
- Save artifacts:

  - Tokenizer: call `save_pretrained()` to `fine_tuned_model/`
  - Adapter: call `peft_model.save_pretrained("fine_tuned_model")`

After training, ensure `fine_tuned_model/` contains:

- `adapter_config.json`, `adapter_model.safetensors` (LoRA adapter)
- `tokenizer.json`, `tokenizer_config.json`, `vocab.txt`, `special_tokens_map.json`


## Running details and interaction

When you start the app:

- You’ll be prompted to enter text.
- The local model produces a label and confidence.
- If confidence is low, the app will “Get a second opinion from an LLM,” then ask you to pick the final label:
  - Choose (1) local model result
  - Choose (2) LLM suggestion
  - Or override with `p` (Positive) or `n` (Negative)

You can adjust the confidence threshold in `main.py` via `CONFIDENCE_THRESHOLD`.
