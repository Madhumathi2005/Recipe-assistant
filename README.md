# Recipe Assistant

A Streamlit app that builds a simple retrieval-augmented generation (RAG) pipeline over a local recipe dataset using Ollama embeddings and chat models.

## Files
- `streamlit_app.py` - main Streamlit app
- `recipes.txt` - text dataset used for recipe retrieval
- `requirements.txt` - Python dependencies

## Setup
1. Create a Python environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Run
```bash
streamlit run streamlit_app.py
```

## Notes
- The app embeds the recipe dataset once and caches the results using Streamlit.
- The app retrieves the most relevant recipe context for a question and then generates an answer using the Ollama chat model.
- If `recipes.txt` is missing, the app creates a fallback recipe dataset automatically.
