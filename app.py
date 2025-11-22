import streamlit as st
import pandas as pd
import joblib 

MODELS_DIR = 'models/'
DATA_DIR = 'data/'

@st.cache_data
def load_assests():
    try:
        item_sim_df = joblib.load(MODELS_DIR + 'item_sim_df.pkl')

        try:
            content_sim_df = joblib.load(MODELS_DIR + 'content_sim_df.pkl')
        except FileNotFoundError:
            content_sim_df = pd.DataFrame()
        movies_df = pd.read_csv(DATA_DIR + 'movies.csv', index_col='movieId')

        return item_sim_df, content_sim_df, movies_df
    except FileNotFoundError as e:
        st.error(f"Model file not found. Please run recommendation_engine.py first. Error: {e}")
        return None, None, None

    
item_sim_df, content_sim_df, movies_df = load_assests()

def get_recommendations_for_frontend(selected_movie_title, method, W_CF, item_sim_df, content_sim_df, movies_df, top_k=10):

    W_CB = 1.0 - W_CF

    try:
        if selected_movie_title not in movies_df['title'].values:
            return pd.DataFrame({'title': ['Selected Movie not found.'], 'Score': [0.0]})
        
        movie_id = movies_df[movies_df['title'] == selected_movie_title].index[0]

        cf_scores = item_sim_df.get(movie_id)
        cb_scores = content_sim_df.get(movie_id)

        if cf_scores is None:
            raise ValueError("Cf Matrix not available. Run pre_calculations")
        if cb_scores is None and method in ['content', 'hybrid']:
            raise ValueError("Content Matrix not available. Check TMDB data.")
        
        if method == 'item-based':
            final_scores = cf_scores
        elif method == 'content':
            final_scores = cb_scores
        elif method == 'hybrid':
            aligned_scores = pd.DataFrame({'cf': cf_scores, 'cb': cb_scores}).fillna(0)
            final_scores = (W_CF * aligned_scores['cf']) + (W_CB * aligned_scores['cb'])
        
        else:
            raise ValueError("Invalid recommendation method")
        
        if movie_id in final_scores.index:
            final_scores = final_scores.drop(movie_id)

        top_similar_items = final_scores.sort_values(ascending=False).iloc[:top_k]

        recommended_movies = movies_df.loc[top_similar_items.index].copy()
        recommended_movies['Score'] = top_similar_items.values

        return recommended_movies[['title', 'Score']]
    
    except Exception as e:
        st.error(f"An error occurred during recommendation generation: {e}")
        return pd.DataFrame({'title': ['Error generating recommendations.'], 'Score': [0.0]})


    
st.title("Hybrid Recommender System (CF + Content) Recommender")
st.markdown("Choose a strategy to combine **User Behavior** and **TMDB Content Features**")

if item_sim_df is not None:
    
    movie_titles = movies_df['title'].sort_values().tolist()

    method_options = ['item-based', 'content', 'hybrid']
    selected_method = st.selectbox(
        "Select Recommendation Strategy:",
        method_options,
        index=2 if not content_sim_df.empty else 0
    )

    W_CF = 1.0

    if selected_method == 'hybrid' and not content_sim_df.empty:
        st.subheader("Hybrid Weight Tuning")
        W_CF = st.slider("Collaborative Filtering Weight (W_CF)", 0.0, 1.0, 0.6, 0.05)
        W_CB = 1.0 - W_CF
        st.info(f"Content-Based Weight (W_CB automatically set to {W_CB:.2f}")

    elif selected_method == 'content' and content_sim_df.empty:
        st.error("Content-Based Matrix not found. Please run the engine with TMDB data.")
        st.stop()

    selected_movie_title = st.selectbox(
        "Select a Movie You Like:",
        movie_titles
    )

    if st.button('Generate Recommendations'):
        
        with st.spinner(f"Generating Recommendations Using {selected_method.upper()}..."):
            recommendation_df = get_recommendations_for_frontend(
                selected_movie_title,
                selected_method,
                W_CF,
                item_sim_df,
                content_sim_df,
                movies_df,
                top_k=10
            )

        st.subheader(f"Top 10 Movies Recommended via {selected_method.upper()}")
        st.dataframe(recommendation_df)