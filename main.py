import pandas as pd
import re
import spacy
from gensim.corpora import Dictionary
from gensim.models.ldamodel import LdaModel
from gensim.models import CoherenceModel
import pyLDAvis.gensim_models as gensimvis
import pyLDAvis
import matplotlib.pyplot as plt


def format_topics_sentences(ldamodel, corpus, texts):
    """
    Return a DataFrame with:
    - Dominant topic per document
    - Topic contribution
    - Topic keywords
    - Original text (here: title)
    """
    rows = []

    for i, row_list in enumerate(ldamodel[corpus]):
        # If per_word_topics=True, ldamodel[corpus] returns (topics, word_topics, phi_values)
        if isinstance(row_list, tuple):
            row = row_list[0]
        else:
            row = row_list

        if not row:
            continue

        row = sorted(row, key=lambda x: (x[1]), reverse=True)
        topic_num = row[0][0]
        prop_perc = round(row[0][1], 4)
        wp = ldamodel.show_topic(topic_num, topn=10)
        topic_keywords = ", ".join([word for word, _ in wp])

        rows.append((topic_num, prop_perc, topic_keywords, texts[i]))

    result_df = pd.DataFrame(
        rows,
        columns=["Dominant_Topic", "Topic_Perc_Contr", "Topic_Keywords", "Text"]
    )
    return result_df


def main():
    # ==============================
    # 1. CONFIG & LOAD DATA
    # ==============================
    FILE_PATH = "ag_news.csv"   # your CSV
    SAMPLE_SIZE = 10000         # use 10000 for testing, None for full dataset
    N_TOPICS = 4

    print(">> Loading dataset...")
    df = pd.read_csv(FILE_PATH, header=None, names=["label", "title", "description"])

    # Remove the header row that appears as data ("Class Index")
    df = df[df["label"] != "Class Index"].copy()

    # Convert label column to int, then map to category names (ENGLISH)
    df["label"] = df["label"].astype(int)

    label_mapping = {
        1: "World",
        2: "Sports",
        3: "Business",
        4: "Sci/Tech"
    }
    df["label"] = df["label"].map(label_mapping)

    df = df.reset_index(drop=True)

    print("First 5 rows:")
    print(df.head())
    print("\nShape:")
    print(df.shape)
    print("\nNumber of samples per class:")
    print(df["label"].value_counts())

    if SAMPLE_SIZE is not None:
        df = df.head(SAMPLE_SIZE).copy()
        print(f"\n>> Using only the first {SAMPLE_SIZE} rows for testing.")
    else:
        print("\n>> Using the full dataset.")

    # Merge title + description
    df["text"] = df["title"].astype(str) + " " + df["description"].astype(str)

    # ==============================
    # 2. EXPLORATORY DATA ANALYSIS
    # ==============================
    # Figure 3: Barplot – distribution per class
    print("\n--- Figure 3: Barplot - number of samples per class ---")
    df["label"].value_counts().plot(kind="bar", title="Number of samples per class")
    plt.xlabel("Category")
    plt.ylabel("Number of articles")
    plt.show()

    # Figure 4: Histogram – text length
    print("\n--- Figure 4: Histogram - text length ---")
    df["word_count"] = df["text"].apply(lambda x: len(str(x).split()))
    df["word_count"].hist(bins=50, figsize=(10, 6))
    plt.title("Histogram of text length (number of words)")
    plt.xlabel("Number of words")
    plt.ylabel("Frequency")
    plt.show()

    # Figure 5: Example records
    print("\n--- Figure 5: Example records from the dataset (label, title, description) ---")
    print(df[["label", "title", "description"]].head(5).to_string())

    # ==============================
    # 3. TEXT PREPROCESSING (spaCy)
    # ==============================
    print("\n>> Loading spaCy model...")
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

    def clean_text(text):
        # 1. lowercase
        text = str(text).lower()
        # 2. remove punctuation, digits, special chars
        text = re.sub(r"[^a-z\s]", " ", text)

        # 3. tokenization + lemmatization + stopword removal
        doc = nlp(text)
        tokens = [
            token.lemma_
            for token in doc
            if not token.is_stop and token.is_alpha and len(token.lemma_) > 2
        ]
        return tokens

    # Figure 6: raw text before preprocessing
    print("\n--- Figure 6: Raw text example before preprocessing ---")
    print(df["text"].head(3).to_string())

    print("\n>> Cleaning text... (this may take a while)")
    df["cleaned_text"] = df["text"].apply(clean_text)

    # Figure 7: Before/after
    print("\n--- Figure 7: Before/after preprocessing (text vs cleaned_text) ---")
    print(df[["text", "cleaned_text"]].head(2).to_string())

    # Figure 8: final cleaned_text examples
    print("\n--- Figure 8: Final cleaned_text examples ---")
    print(df["cleaned_text"].head(5).to_string())

    # ==============================
    # 4. DICTIONARY & CORPUS
    # ==============================
    print("\n>> Preparing corpus for LDA...")
    texts = df["cleaned_text"].tolist()

    # Create dictionary
    dictionary = Dictionary(texts)
    # Filter extremes
    dictionary.filter_extremes(no_below=5, no_above=0.5)

    # Bag-of-words corpus
    corpus = [dictionary.doc2bow(text) for text in texts]

    print(f"Number of documents in corpus: {len(corpus)}")
    print(f"Number of unique tokens in dictionary: {len(dictionary)}")

    # Figure 9: dictionary preview
    print("\n--- Figure 9: Dictionary preview (first 10 token-id pairs) ---")
    print(list(dictionary.token2id.items())[:10])

    # Figure 10: bag-of-words example
    if len(corpus) > 0:
        print("\n--- Figure 10: Bag-of-words representation (first document) ---")
        print(corpus[0])

    # ==============================
    # 5. TRAIN LDA MODEL
    # ==============================
    print("\n>> Training LDA model...")

    lda_model = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=N_TOPICS,
        random_state=42,
        chunksize=100,
        passes=10,
        alpha="auto",
        per_word_topics=True,
    )

    print("\n>> LDA model trained successfully.")

    # Figure 12: topics
    print("\n--- Figure 12: Topics discovered by the model (top 10 words per topic) ---")
    topics = lda_model.print_topics(num_topics=N_TOPICS, num_words=10)
    for topic in topics:
        print(topic)

    # ==============================
    # 6. DOMINANT TOPIC PER DOCUMENT
    # ==============================
    print("\n>> Assigning dominant topic to each document...")

    df_topics = format_topics_sentences(
        ldamodel=lda_model,
        corpus=corpus,
        texts=df["title"].tolist()
    )

    df_topics = df_topics.reset_index(drop=True)
    df_topics.index.name = "Document_No"

    print("\n--- Figure 13: Dominant topic per document (first 5) ---")
    print(df_topics.head(5).to_string())

    # ==============================
    # 7. COHERENCE SCORE (EVALUATION)
    # ==============================
    print("\n--- Figure 15: Computing Coherence Score (c_v) ---")

    coherence_model = CoherenceModel(
        model=lda_model,
        texts=texts,
        dictionary=dictionary,
        coherence="c_v"
    )
    coherence_score = coherence_model.get_coherence()

    print("=" * 40)
    print(f"Coherence Score (c_v): {coherence_score:.4f}")
    print("=" * 40)

    # ==============================
    # 8. pyLDAvis VISUALIZATION
    # ==============================
    print("\n--- Figure 14: Generating pyLDAvis HTML file ---")
    vis_data = gensimvis.prepare(lda_model, corpus, dictionary)
    pyLDAvis.save_html(vis_data, "lda_visualization.html")
    print("Successfully saved: lda_visualization.html")
    print("\n--- END OF EXECUTION ---")


if __name__ == "__main__":
    main()
