import os
import ollama
import streamlit as st

# Page layout
st.set_page_config(page_title="Recipe Assistant", layout="centered")
st.title("Recipe Assistant")
st.write("Ask questions based on your local recipe dataset.")

EMBEDDING_MODEL = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:latest"
LANGUAGE_MODEL = "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF"
DATASET_PATH = "recipes.txt"

# --- Vector database setup ---
@st.cache_resource
def initialize_vector_db():
    if not os.path.exists(DATASET_PATH):
        with open(DATASET_PATH, "w", encoding="utf-8") as file:
            file.write("Spaghetti carbonara uses eggs, pancetta, Parmesan cheese, black pepper, and spaghetti noodles.\n")
            file.write("To make a basic omelette, whisk eggs with salt and pepper, cook in butter, and add cheese or vegetables before folding.\n")
            file.write("Chicken stir-fry is made with sliced chicken breast, soy sauce, garlic, ginger, and mixed vegetables served over rice.\n")
            file.write("Classic guacamole combines ripe avocados, lime juice, chopped onion, cilantro, tomato, and salt.\n")
            file.write("Roasted vegetables are tossed with olive oil, salt, pepper, and herbs, then baked until tender and caramelized.\n")

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = [line.strip() for line in file if line.strip()]

    vector_db = []
    status = st.empty()
    progress = st.progress(0)

    for index, chunk in enumerate(dataset, start=1):
        status.text(f"Embedding chunk {index}/{len(dataset)}")
        try:
            response = ollama.embed(model=EMBEDDING_MODEL, input=chunk)
            embedding = response["embeddings"][0]
            vector_db.append((chunk, embedding))
        except Exception as exc:
            st.error(f"Embedding failed for chunk {index}: {exc}")
            return []
        progress.progress(index / len(dataset))

    status.empty()
    progress.empty()
    return vector_db

VECTOR_DB = initialize_vector_db()

# --- Helpers ---
def cosine_similarity(a, b):
    dot_product = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)


def retrieve(query, top_n=3):
    if not VECTOR_DB:
        return []

    try:
        query_embedding = ollama.embed(model=EMBEDDING_MODEL, input=query)["embeddings"][0]
    except Exception as exc:
        st.error(f"Failed to compute query embedding: {exc}")
        return []

    similarities = [
        (chunk, cosine_similarity(query_embedding, embedding))
        for chunk, embedding in VECTOR_DB
    ]
    similarities.sort(key=lambda item: item[1], reverse=True)
    return similarities[:top_n]

# --- UI ---
with st.sidebar:
    st.header("Vector DB")
    st.write(f"Loaded {len(VECTOR_DB)} recipes from {DATASET_PATH}.")
    st.markdown("---")
    st.write("The most relevant recipe steps or tips appear here after you ask a question.")
    context_placeholder = st.empty()

query = st.text_input("Ask a question about recipes:", placeholder="e.g., How do I make carbonara?")

if query:
    retrieved_knowledge = retrieve(query)

    if retrieved_knowledge:
        context_lines = []
        for chunk, score in retrieved_knowledge:
            context_placeholder.markdown(f"**Score:** `{score:.2f}`  \n*{chunk}*")
            context_lines.append(f" - {chunk}")

        system_prompt = (
            "You are a helpful chatbot.\n"
            "Use only the following pieces of context to answer the question. Don't make up any new information:\n"
            f"{chr(10).join(context_lines)}"
        )

        st.subheader("Answer")
        response_box = st.empty()
        answer_text = ""

        try:
            stream = ollama.chat(
                model=LANGUAGE_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query},
                ],
                stream=True,
            )

            for chunk in stream:
                token = chunk.get("message", {}).get("content", "")
                answer_text += token
                response_box.markdown(answer_text + "▌")

            response_box.markdown(answer_text)
        except Exception as exc:
            st.error(f"Chat generation failed: {exc}")
    else:
        st.warning("No context was retrieved. Please check the dataset or try another query.")

else:
    context_placeholder.info("Enter a question to retrieve the most relevant cat facts.")
