import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- Load and preprocess book data ---
df = pd.read_csv(r"C:\Users\Mansi\.vscode\book_recommendation_system\cleaned_audible_catalog.csv")  
df['text_nlp'] = df['Book Name'] + ' ' + df['Author_x'] + ' ' + df['Description'] + ' ' + df['Genre']

# --- TF-IDF Vectorization for recommendations ---
vectorizer = TfidfVectorizer(max_features=1000)
tfidf_matrix = vectorizer.fit_transform(df['text_nlp'])
cos_sim = cosine_similarity(tfidf_matrix)

# --- Streamlit Page Setup ---
st.set_page_config(page_title="Book Recommendation App", layout="wide")

# --- Sidebar Navigation ---
page = st.sidebar.radio('Select Page', ['Introduction', 'Recommendation'])

if page == 'Introduction':
    st.title("📚 Book Recommendation App")
    st.write(
        """
        Welcome!  
        This interactive app helps you discover new books tailored to your interests.  
        Select a book on the Recommendation page to see five similar suggestions.  
        All recommendations are powered by advanced NLP (TF-IDF + cosine similarity).
        """
    )
elif page == 'Recommendation':
    st.title("✨ Find Your Next Book!")
    book_options = df['Book Name'].drop_duplicates().tolist()
    selected_book = st.selectbox("Choose a book for recommendations", book_options)

    if selected_book:
        # Index(es) of the selected book
        indices = df[df['Book Name'] == selected_book].index.tolist()
        # Compute similarity scores for all selected indices, average if duplicated
        sim_scores = [cos_sim[i] for i in indices]
        avg_sim = pd.Series(sum(sim_scores) / len(sim_scores))

        # Exclude all occurrences of the selected book itself
        recommended_indices = [i for i in avg_sim.sort_values(ascending=False).index
                              if df.iloc[i]['Book Name'] != selected_book]
        # Build DataFrame of recommended books and drop duplicate names for pure relevance
        recommended_df = df.iloc[recommended_indices][["Book Name", "Author_x", "Genre"]].drop_duplicates("Book Name")
        top_recommended = recommended_df.head(5)

        st.subheader("Recommended Books:")
        for _, row in top_recommended.iterrows():
            st.markdown(
                f"""
                <div style='padding:8px; border-radius:8px; background-color:#f7f7fa; margin-bottom:6px'>
                    <b>{row['Book Name']}</b>  
                    <span style='color:#444; background:#eaf; border-radius:4px; padding:2px 6px; font-size:90%; margin-left:6px'>by {row['Author_x']}</span>
                    <span style='color:#276ef1; background:#e8fafd; border-radius:4px; padding:2px 6px; font-size:90%; margin-left:6px'>{row['Genre']}</span>
                </div>
                """, unsafe_allow_html=True
            )
