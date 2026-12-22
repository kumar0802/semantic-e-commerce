"""
TF-IDF vs Sentence-Embeddings semantic search on a fashion e-commerce corpus,
augmented with Groq LLM analysis (RAG stylist + comparison + LLM-as-a-Judge).

Run:  streamlit run app.py
Needs fashion_ecommerce_corpus_100.csv (columns: doc_id, description) in the same
folder as this file, or upload it from the sidebar.
"""
import json
import os
from pathlib import Path

from groq import Groq
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="TF-IDF vs Embeddings", page_icon="🔎", layout="wide")

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
CSV_PATH = Path(__file__).parent / "fashion_ecommerce_corpus_100.csv"
MODEL_NAME = "all-MiniLM-L6-v2"
GROQ_MODELS = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
]

QUERIES = [
    "Something airy and sweat-friendly to wear on a hot humid beach holiday",
    "Shoes that won't hurt my feet while dancing at a wedding",
    "180 GSM combed ringspun cotton",
    "Outfit for a job interview at a corporate law firm",
    "Warm winter coat for sub-zero snow weather",
    "Bag to carry my notebook computer to the office",
    "Stretchy pants for gym squats",
    "Traditional Indian bridal silk outfit",
    "Waterproof footwear for muddy mountain treks",
    "Light jacket to block wind near the ocean",
]

# DRAFT ground truth - verify against your CSV (you can also edit it inside the app)
DEFAULT_RELEVANT = [
    ["DOC_007", "DOC_027", "DOC_060"],
    ["DOC_071", "DOC_080"],
    ["DOC_001"],
    ["DOC_046", "DOC_019", "DOC_034"],
    ["DOC_050", "DOC_044"],
    ["DOC_081"],
    ["DOC_022"],
    ["DOC_056", "DOC_061"],
    ["DOC_072"],
    ["DOC_053"],
]


# ----------------------------------------------------------------------------
# Data + models (cached so they are built only once)
# ----------------------------------------------------------------------------
def load_corpus():
    uploaded = st.sidebar.file_uploader("Corpus CSV (doc_id, description)", type="csv")
    if uploaded is not None:
        df = pd.read_csv(uploaded)
    elif CSV_PATH.exists():
        df = pd.read_csv(CSV_PATH)
    else:
        st.info(
            "Put `fashion_ecommerce_corpus_100.csv` in the same folder as `app.py`, "
            "or upload it from the sidebar."
        )
        st.stop()

    missing = {"doc_id", "description"} - set(df.columns)
    if missing:
        st.error(f"CSV is missing required column(s): {', '.join(sorted(missing))}")
        st.stop()

    df = df.dropna(subset=["description"]).reset_index(drop=True)
    return df["doc_id"].astype(str).tolist(), df["description"].astype(str).tolist()


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedder():
    return SentenceTransformer(MODEL_NAME)


@st.cache_resource(show_spinner="Building TF-IDF index...")
def build_tfidf(documents: tuple):
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    doc_matrix = vectorizer.fit_transform(documents)
    return vectorizer, doc_matrix


@st.cache_data(show_spinner="Encoding documents...")
def encode_documents(documents: tuple):
    return get_embedder().encode(list(documents), normalize_embeddings=True)


@st.cache_data(show_spinner=False)
def encode_queries(queries: tuple):
    return get_embedder().encode(list(queries), normalize_embeddings=True)


def score_queries(queries, documents):
    """Return (tfidf_sim, embed_sim), each of shape (n_queries, n_docs)."""
    docs = tuple(documents)
    vectorizer, doc_matrix = build_tfidf(docs)
    tfidf_sim = cosine_similarity(vectorizer.transform(list(queries)), doc_matrix)
    embed_sim = cosine_similarity(encode_queries(tuple(queries)), encode_documents(docs))
    return tfidf_sim, embed_sim


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def top_k_matrix(sim, k):
    """Binary matrix: 1 where the document is in the query's top-k."""
    pred = np.zeros_like(sim, dtype=int)
    for q in range(sim.shape[0]):
        pred[q, np.argsort(sim[q])[::-1][:k]] = 1
    return pred


def reciprocal_ranks(sim, y_true):
    rr = []
    for q in range(sim.shape[0]):
        ranked = np.argsort(sim[q])[::-1]
        pos = next((r for r, i in enumerate(ranked, 1) if y_true[q, i] == 1), None)
        rr.append(1 / pos if pos else 0.0)
    return np.array(rr)


def evaluate(sim, y_true, k, name):
    """Aggregate metrics over the labelled queries only."""
    mask = y_true.sum(axis=1) > 0
    sim_m, yt_m = sim[mask], y_true[mask]
    y_pred = top_k_matrix(sim_m, k)
    yt, yp = yt_m.ravel(), y_pred.ravel()
    cm = confusion_matrix(yt, yp, labels=[0, 1])  # [[TN, FP], [FN, TP]]
    hit1 = np.mean([yt_m[q, np.argmax(sim_m[q])] for q in range(len(sim_m))])
    summary = {
        "Method": name,
        f"Precision@{k}": precision_score(yt, yp, zero_division=0),
        f"Recall@{k}": recall_score(yt, yp, zero_division=0),
        f"F1@{k}": f1_score(yt, yp, zero_division=0),
        "Accuracy": accuracy_score(yt, yp),
        "Hit@1": hit1,
        "MRR": reciprocal_ranks(sim_m, yt_m).mean(),
    }
    return cm, summary


def per_query_table(queries, tfidf_sim, embed_sim, y_true, k):
    rr_t = reciprocal_ranks(tfidf_sim, y_true)
    rr_e = reciprocal_ranks(embed_sim, y_true)
    pred_t, pred_e = top_k_matrix(tfidf_sim, k), top_k_matrix(embed_sim, k)
    rows = []
    for q, query in enumerate(queries):
        n_rel = int(y_true[q].sum())
        if n_rel == 0:
            continue
        tp_t = int((pred_t[q] & y_true[q]).sum())
        tp_e = int((pred_e[q] & y_true[q]).sum())
        rows.append(
            {
                "Query": query,
                "Relevant docs": n_rel,
                f"TFIDF P@{k}": round(tp_t / k, 3),
                f"TFIDF R@{k}": round(tp_t / n_rel, 3),
                "TFIDF RR": round(rr_t[q], 3),
                f"Embed P@{k}": round(tp_e / k, 3),
                f"Embed R@{k}": round(tp_e / n_rel, 3),
                "Embed RR": round(rr_e[q], 3),
            }
        )
    return pd.DataFrame(rows)


def confusion_figure(cm, title, k):
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    ax.set_title(f"{title} (top-{k})")
    labels = ["Not relevant", "Relevant"]
    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted (in top-K?)")
    ax.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, int(cm[i, j]), ha="center", va="center", fontsize=14,
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# UI & Groq helpers
# ----------------------------------------------------------------------------
def render_results(sim_row, k, doc_ids, documents, relevant_ids=None):
    top = np.argsort(sim_row)[::-1][:k]
    for rank, idx in enumerate(top, 1):
        flag = ""
        if relevant_ids is not None:
            flag = " ✅" if doc_ids[idx] in relevant_ids else " ❌"
        st.markdown(f"**{rank}. {doc_ids[idx]}** · score `{sim_row[idx]:.4f}`{flag}")
        st.caption(documents[idx])
        if sim_row[idx] == 0:
            st.caption("⚠️ No word overlap with the query (score is 0).")


def format_top_k(sim_row, k, doc_ids, documents):
    top = np.argsort(sim_row)[::-1][:k]
    return "\n".join(
        f"{rank}. [{doc_ids[idx]}] (score: {sim_row[idx]:.4f}): {documents[idx]}"
        for rank, idx in enumerate(top, 1)
    )


def get_groq_client(api_key: str) -> Groq:
    return Groq(api_key=api_key)


def stream_groq_analysis(api_key, model_name, query, tfidf_row, embed_row, k, doc_ids, documents):
    client = get_groq_client(api_key)
    tfidf_text = format_top_k(tfidf_row, k, doc_ids, documents)
    embed_text = format_top_k(embed_row, k, doc_ids, documents)

    prompt = f"""You are an expert Information Retrieval analyst and fashion stylist.
A user searched a fashion e-commerce catalog for:
"{query}"

Top-{k} TF-IDF (lexical) results:
{tfidf_text}

Top-{k} Sentence Embeddings (semantic) results:
{embed_text}

Respond concisely with:
1. **Best Recommendation (RAG)**: Pick 1-2 best items from either list and explain why they fit.
2. **Method Comparison**: Explain why TF-IDF vs. Sentence Embeddings agreed or disagreed (keyword overlap vs. semantic meaning).
"""
    stream = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": "You are a concise, helpful search analyst and stylist."},
            {"role": "user", "content": prompt},
        ],
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            yield delta


def judge_queries_with_groq(api_key, model_name, queries, tfidf_sim, embed_sim, k, doc_ids, documents):
    client = get_groq_client(api_key)
    doc_map = dict(zip(doc_ids, documents))
    judgments = []

    for q_idx, query in enumerate(queries):
        top_t = np.argsort(tfidf_sim[q_idx])[::-1][:k]
        top_e = np.argsort(embed_sim[q_idx])[::-1][:k]
        candidate_ids = list(dict.fromkeys([doc_ids[i] for i in top_t] + [doc_ids[i] for i in top_e]))
        candidates_text = "\n".join(f"- {cid}: {doc_map[cid]}" for cid in candidate_ids)

        prompt = f"""Query: "{query}"
Candidate fashion products:
{candidates_text}

Return ONLY a JSON object with key "relevant_doc_ids" containing a list of doc_ids that are genuinely relevant to the query."""
        completion = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "You are a strict relevance judge. Output valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
        )
        raw = completion.choices[0].message.content or "{}"
        parsed = json.loads(raw)
        rel_ids = [d for d in parsed.get("relevant_doc_ids", []) if d in doc_map]
        judgments.append(", ".join(rel_ids))
    return judgments


# ----------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------
st.title("🔎 TF-IDF vs Sentence Embeddings")
st.caption(
    f"Lexical search (TF-IDF + cosine) compared with semantic search "
    f"(`{MODEL_NAME}` + cosine) on a fashion e-commerce corpus, plus Groq LLM analysis."
)

doc_ids, documents = load_corpus()
id_lookup = {d.lower(): d for d in doc_ids}
id_to_idx = {d: i for i, d in enumerate(doc_ids)}

st.sidebar.header("Settings")
K = st.sidebar.slider("Top-K results", min_value=1, max_value=10, value=3)
st.sidebar.write(f"Corpus size: **{len(documents)}** documents")
st.sidebar.write(f"Embedding model: `{MODEL_NAME}`")

st.sidebar.divider()
st.sidebar.header("Groq LLM")
default_groq_key = st.secrets.get("GROQ_API_KEY", os.environ.get("GROQ_API_KEY", "")) if hasattr(st, "secrets") else os.environ.get("GROQ_API_KEY", "")
groq_api_key = st.sidebar.text_input(
    "Groq API Key",
    type="password",
    value=default_groq_key,
    help="Get your key from console.groq.com/keys",
)
groq_model = st.sidebar.selectbox("Groq Model", GROQ_MODELS, index=0)

# Pre-compute similarity matrices for the 10 test queries
tfidf_sim, embed_sim = score_queries(QUERIES, documents)

# ---- Editable ground-truth labels -----------------------------------------
if "labels_df" not in st.session_state:
    st.session_state.labels_df = pd.DataFrame(
        {"Query": QUERIES, "Relevant doc IDs": [", ".join(r) for r in DEFAULT_RELEVANT]}
    )

with st.expander("✏️ Ground-truth relevance labels (used by the ✅/❌ marks and the Evaluation tab)"):
    st.caption(
        "Comma-separated doc IDs that you consider relevant for each query. "
        "The defaults are a draft: check them against your corpus."
    )
    edited_labels = st.data_editor(
        st.session_state.labels_df, disabled=["Query"], hide_index=True, key="labels_editor"
    )
    st.session_state.labels_df = edited_labels

relevant_sets, unknown_ids = [], set()
for cell in st.session_state.labels_df["Relevant doc IDs"]:
    found = set()
    for token in str(cell).split(","):
        token = token.strip()
        if not token:
            continue
        if token.lower() in id_lookup:
            found.add(id_lookup[token.lower()])
        else:
            unknown_ids.add(token)
    relevant_sets.append(found)
if unknown_ids:
    st.warning(f"Ignored label IDs not found in the corpus: {', '.join(sorted(unknown_ids))}")

y_true = np.zeros((len(QUERIES), len(documents)), dtype=int)
for q, rel in enumerate(relevant_sets):
    for d in rel:
        y_true[q, id_to_idx[d]] = 1

tab_live, tab_compare, tab_eval = st.tabs(["🔎 Live search", "📋 Test queries", "📊 Evaluation"])

# ---- Tab 1: live search -----------------------------------------------------
with tab_live:
    example = st.selectbox("Pick an example query", ["(none)"] + QUERIES)
    typed = st.text_input("...or type your own query")
    query = typed.strip() or ("" if example == "(none)" else example)

    if not query:
        st.info("Choose an example or type a query to see both methods side by side.")
    else:
        q_tfidf, q_embed = score_queries([query], documents)
        left, right = st.columns(2)
        with left:
            st.subheader("TF-IDF (lexical)")
            render_results(q_tfidf[0], K, doc_ids, documents)
        with right:
            st.subheader("Sentence embeddings (semantic)")
            render_results(q_embed[0], K, doc_ids, documents)

        st.divider()
        st.subheader("✨ AI Search Analyst & Stylist (Groq)")
        if not groq_api_key:
            st.info("Enter your Groq API key in the sidebar to stream RAG recommendations and analysis.")
        elif st.button("Analyze & Recommend with Groq", type="primary"):
            try:
                st.write_stream(
                    stream_groq_analysis(
                        groq_api_key, groq_model, query, q_tfidf[0], q_embed[0], K, doc_ids, documents
                    )
                )
            except Exception as e:
                st.error(f"Groq API Error: {e}")

# ---- Tab 2: the 10 test queries ----------------------------------------------
with tab_compare:
    st.caption("✅ = document is in your relevance labels, ❌ = it is not.")
    rows = []
    for q, query_text in enumerate(QUERIES):
        rel = relevant_sets[q] if relevant_sets[q] else None
        with st.expander(f"Query {q + 1}: {query_text}"):
            left, right = st.columns(2)
            with left:
                st.markdown("**TF-IDF**")
                render_results(tfidf_sim[q], K, doc_ids, documents, rel)
            with right:
                st.markdown("**Sentence embeddings**")
                render_results(embed_sim[q], K, doc_ids, documents, rel)

        top_t = np.argsort(tfidf_sim[q])[::-1][:K]
        top_e = np.argsort(embed_sim[q])[::-1][:K]
        row = {"Query": query_text}
        for r in range(K):
            row[f"TFIDF_Top{r + 1}"] = f"{doc_ids[top_t[r]]} ({tfidf_sim[q][top_t[r]]:.3f})"
        for r in range(K):
            row[f"Embed_Top{r + 1}"] = f"{doc_ids[top_e[r]]} ({embed_sim[q][top_e[r]]:.3f})"
        rows.append(row)

    results_df = pd.DataFrame(rows)
    st.subheader("Summary table")
    st.dataframe(results_df, hide_index=True)
    st.download_button(
        "⬇️ Download summary CSV",
        results_df.to_csv(index=False).encode("utf-8"),
        file_name="tfidf_vs_embeddings_results.csv",
        mime="text/csv",
    )

# ---- Tab 3: evaluation --------------------------------------------------------
with tab_eval:
    if groq_api_key and st.button("⚖️ Auto-fill relevance labels with Groq (LLM-as-a-Judge)"):
        with st.spinner(f"Judging candidate docs with {groq_model}..."):
            try:
                judged_ids = judge_queries_with_groq(
                    groq_api_key, groq_model, QUERIES, tfidf_sim, embed_sim, K, doc_ids, documents
                )
                updated = st.session_state.labels_df.copy()
                updated["Relevant doc IDs"] = judged_ids
                st.session_state.labels_df = updated
                st.rerun()
            except Exception as e:
                st.error(f"Groq Judge Error: {e}")

    if y_true.sum() == 0:
        st.info("Add at least one relevant doc ID in the labels editor above (or use Groq LLM-as-a-Judge) to see the evaluation.")
    else:
        cm_t, sum_t = evaluate(tfidf_sim, y_true, K, "TF-IDF")
        cm_e, sum_e = evaluate(embed_sim, y_true, K, "Sentence Embeddings")
        scores_df = pd.DataFrame([sum_t, sum_e]).set_index("Method").round(3)

        st.subheader("Overall scores")
        st.dataframe(scores_df)
        st.caption(
            "A document counts as *predicted relevant* if it is in the top-K. Accuracy looks high "
            "because almost all query-document pairs are true negatives, so judge the methods "
            "by precision, recall, F1, Hit@1 and MRR. Only queries with labels are included."
        )

        chart_cols = [c for c in scores_df.columns if c != "Accuracy"]
        st.bar_chart(scores_df[chart_cols].T)

        st.subheader("Confusion matrices")
        c1, c2 = st.columns(2)
        for col, cm, title in [(c1, cm_t, "TF-IDF"), (c2, cm_e, "Sentence Embeddings")]:
            with col:
                fig = confusion_figure(cm, title, K)
                st.pyplot(fig)
                plt.close(fig)
                tn, fp, fn, tp = cm.ravel()
                st.write(f"TP = **{tp}**, FP = **{fp}**, FN = **{fn}**, TN = **{tn}**")

        st.subheader("Per-query scores")
        pq_df = per_query_table(QUERIES, tfidf_sim, embed_sim, y_true, K)
        st.dataframe(pq_df, hide_index=True)

        d1, d2 = st.columns(2)
        d1.download_button(
            "⬇️ Download overall scores CSV",
            scores_df.to_csv().encode("utf-8"),
            file_name="evaluation_scores.csv",
            mime="text/csv",
        )
        d2.download_button(
            "⬇️ Download per-query scores CSV",
            pq_df.to_csv(index=False).encode("utf-8"),
            file_name="per_query_scores.csv",
            mime="text/csv",
        )
