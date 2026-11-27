import re
import nltk
import numpy as np
import pandas as pd
import streamlit as st
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Fashion Search: TF-IDF vs. Embeddings",
    layout="wide",
)

DEFAULT_QUERIES = [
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

MODEL_NAME = "all-MiniLM-L6-v2"


@st.cache_resource
def load_nltk_and_model():
    for pkg in ["wordnet", "omw-1.4"]:
        nltk.download(pkg, quiet=True)
    stemmer = PorterStemmer()
    lemmatizer = WordNetLemmatizer()
    embedder = SentenceTransformer(MODEL_NAME)
    return stemmer, lemmatizer, embedder


def build_tokenizer(mode: str, stemmer: PorterStemmer, lemmatizer: WordNetLemmatizer):
    def tokenize(text: str) -> list[str]:
        tokens = re.findall(r"[a-z0-9]+", str(text).lower())
        tokens = [t for t in tokens if t not in ENGLISH_STOP_WORDS]
        if mode in ("lemma", "lemma_stem"):
            tokens = [lemmatizer.lemmatize(t) for t in tokens]
        if mode in ("stem", "lemma_stem"):
            tokens = [stemmer.stem(t) for t in tokens]
        return tokens

    return tokenize


@st.cache_data
def load_corpus(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required_cols = {"doc_id", "description"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required_cols}")
    return df.dropna(subset=["description"]).reset_index(drop=True)


@st.cache_resource
def build_tfidf_index(
    documents: tuple[str, ...],
    preprocess_mode: str,
    _stemmer: PorterStemmer,
    _lemmatizer: WordNetLemmatizer,
):
    if preprocess_mode == "none":
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    else:
        tokenizer = build_tokenizer(preprocess_mode, _stemmer, _lemmatizer)
        vectorizer = TfidfVectorizer(
            tokenizer=tokenizer,
            token_pattern=None,
            ngram_range=(1, 2),
        )
    doc_matrix = vectorizer.fit_transform(list(documents))
    return vectorizer, doc_matrix


@st.cache_data
def build_doc_embeddings(documents: list[str], _embedder: SentenceTransformer) -> np.ndarray:
    return _embedder.encode(documents, normalize_embeddings=True)


def rank_top_k(scores: np.ndarray, df: pd.DataFrame, top_k: int) -> pd.DataFrame:
    top_idx = np.argsort(scores)[::-1][:top_k]
    return pd.DataFrame(
        {
            "Rank": range(1, len(top_idx) + 1),
            "Doc ID": [df.loc[i, "doc_id"] for i in top_idx],
            "Score": [round(float(scores[i]), 4) for i in top_idx],
            "Description": [df.loc[i, "description"] for i in top_idx],
        }
    )


def main():
    st.title("Fashion E-Commerce Search: TF-IDF vs. Sentence Embeddings")
    st.caption(f"Comparing lexical TF-IDF (1–2 n-grams) against semantic `{MODEL_NAME}` embeddings.")

    stemmer, lemmatizer, embedder = load_nltk_and_model()

    with st.sidebar:
        st.header("Settings")
        csv_path = st.text_input("Corpus CSV path", value="fashion_ecommerce_corpus_100.csv")
        top_k = st.slider("Top-K results", min_value=1, max_value=10, value=3)
        preprocess_mode = st.selectbox(
            "TF-IDF preprocessing",
            options=["none", "lemma", "stem", "lemma_stem"],
            index=0,
        )

    try:
        df = load_corpus(csv_path)
    except Exception as exc:
        st.error(f"Could not load corpus: {exc}")
        return

    documents = df["description"].tolist()
    _, tfidf_doc_matrix = build_tfidf_index(documents, preprocess_mode, stemmer, lemmatizer)
    doc_embeddings = build_doc_embeddings(documents, embedder)

    st.subheader("Query Input")
    preset_choice = st.selectbox(
        "Pick a sample query (or type your own below)",
        options=["Custom query..."] + DEFAULT_QUERIES,
        index=1,
    )
    default_text = "" if preset_choice == "Custom query..." else preset_choice
    query = st.text_input("Search query", value=default_text, placeholder="e.g., Breathable linen shirt for summer")

    if query.strip():
        tfidf_vec, _ = build_tfidf_index(documents, preprocess_mode, stemmer, lemmatizer)
        tfidf_q_vec = tfidf_vec.transform([query])
        tfidf_scores = cosine_similarity(tfidf_q_vec, tfidf_doc_matrix)[0]

        query_emb = embedder.encode([query], normalize_embeddings=True)
        embed_scores = cosine_similarity(query_emb, doc_embeddings)[0]

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### TF-IDF (Lexical)")
            st.dataframe(rank_top_k(tfidf_scores, df, top_k), use_container_width=True, hide_index=True)

        with col2:
            st.markdown(f"### Sentence Embeddings (`{MODEL_NAME}`)")
            st.dataframe(rank_top_k(embed_scores, df, top_k), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Batch Evaluation (All 10 Benchmark Queries)")

    if st.button("Generate Comparison Table"):
        tfidf_vec, _ = build_tfidf_index(documents, preprocess_mode, stemmer, lemmatizer)
        tfidf_q_matrix = tfidf_vec.transform(DEFAULT_QUERIES)
        tfidf_sim = cosine_similarity(tfidf_q_matrix, tfidf_doc_matrix)

        q_embs = embedder.encode(DEFAULT_QUERIES, normalize_embeddings=True)
        embed_sim = cosine_similarity(q_embs, doc_embeddings)

        rows = []
        for q_idx, q_text in enumerate(DEFAULT_QUERIES):
            t_idx = np.argsort(tfidf_sim[q_idx])[::-1][:3]
            e_idx = np.argsort(embed_sim[q_idx])[::-1][:3]
            rows.append(
                {
                    "Query": q_text,
                    "TFIDF_Top1": f"{df.loc[t_idx[0], 'doc_id']} ({tfidf_sim[q_idx, t_idx[0]]:.3f})",
                    "TFIDF_Top2": f"{df.loc[t_idx[1], 'doc_id']} ({tfidf_sim[q_idx, t_idx[1]]:.3f})",
                    "TFIDF_Top3": f"{df.loc[t_idx[2], 'doc_id']} ({tfidf_sim[q_idx, t_idx[2]]:.3f})",
                    "Embed_Top1": f"{df.loc[e_idx[0], 'doc_id']} ({embed_sim[q_idx, e_idx[0]]:.3f})",
                    "Embed_Top2": f"{df.loc[e_idx[1], 'doc_id']} ({embed_sim[q_idx, e_idx[1]]:.3f})",
                    "Embed_Top3": f"{df.loc[e_idx[2], 'doc_id']} ({embed_sim[q_idx, e_idx[2]]:.3f})",
                }
            )

        results_df = pd.DataFrame(rows)
        st.dataframe(results_df, use_container_width=True, hide_index=True)
        st.download_button(
            label="Download tfidf_vs_embeddings_results.csv",
            data=results_df.to_csv(index=False).encode("utf-8"),
            file_name="tfidf_vs_embeddings_results.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
