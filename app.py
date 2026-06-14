import streamlit as st
import pandas as pd
import pickle
from sklearn.metrics.pairwise import cosine_similarity

# Page Config
st.set_page_config(
    page_title="Course Recommendation System",
    page_icon="🎓",
    layout="wide"
)

# Load Dataset
master_df = pd.read_csv("master_dataset.csv")

# Load TF-IDF Model
with open("tfidf.pkl", "rb") as f:
    tfidf = pickle.load(f)

# Create TF-IDF Matrix
tfidf_matrix = tfidf.transform(master_df["tags"])

# Recommendation Function
def recommend_courses(query, top_n=10):

    query_vector = tfidf.transform([query])

    similarity_scores = cosine_similarity(
        query_vector,
        tfidf_matrix
    ).flatten()

    top_indices = similarity_scores.argsort()[-top_n:][::-1]

    results = master_df.iloc[top_indices][
        ["title", "platform", "level"]
    ]

    return results.reset_index(drop=True)

# UI
st.title("🎓 Personalized Course Recommendation System")

st.markdown(
    "Get the best online courses based on your interests and skills."
)

query = st.text_input(
    "Enter a skill or topic",
    placeholder="Python, Machine Learning, Data Science..."
)

if st.button("🔍 Recommend Courses"):

    if query.strip() == "":
        st.warning("Please enter a topic.")
    else:

        recommendations = recommend_courses(query)

        st.success(f"Top {len(recommendations)} Recommendations")

        for index, row in recommendations.iterrows():

            st.markdown(
                f"""
### {index+1}. {row['title']}

**Platform:** {row['platform']}

**Level:** {row['level']}

---
"""
            )