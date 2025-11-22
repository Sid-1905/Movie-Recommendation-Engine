import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import ast
import os

DATA_DIR = 'data/'
MODELS_DIR = 'models/'

class HybridFilteringEngine:

    def __init__(self):
        self.ratings_df = None
        self.movies_df = None
        self.R_df = None
        self.item_sim_df = None
        self.content_sim_df = None
        self.movies_features = None
        
    def load_data(self):
        self.ratings_df = pd.read_csv(DATA_DIR + 'ratings.csv')
        self.movies_df = pd.read_csv(DATA_DIR + 'movies.csv')
        links_df = pd.read_csv(DATA_DIR + 'links.csv')
        
        tmdb_features_df = None

        try:
            tmdb_movies_df = pd.read_csv(DATA_DIR + 'tmdb_movies.csv')
            tmdb_credits_df = pd.read_csv(DATA_DIR + 'tmdb_credits.csv')

            tmdb_movies_df.rename(columns={'id': 'tmdbId'}, inplace=True)
            tmdb_credits_df.rename(columns={'movie_id': 'tmdbId'}, inplace=True)

            if 'id' in tmdb_credits_df.columns:
                tmdb_credits_df.rename(columns={'id': 'tmdbId'}, inplace=True)
            
            tmdb_movies_df['tmdbId'] = pd.to_numeric(tmdb_movies_df['tmdbId'], errors='coerce')
            tmdb_credits_df['tmdbId'] = pd.to_numeric(tmdb_credits_df['tmdbId'], errors='coerce')
            
            tmdb_movies_df.dropna(subset=['tmdbId'], inplace=True)
            tmdb_credits_df.dropna(subset=['tmdbId'], inplace=True)

            tmdb_movies_df['tmdbId'] = tmdb_movies_df['tmdbId'].astype(float)
            tmdb_credits_df['tmdbId'] = tmdb_credits_df['tmdbId'].astype(float)

            tmdb_features_df = tmdb_movies_df.merge(
                tmdb_credits_df[['tmdbId', 'cast', 'crew']],
                on='tmdbId',
                how='inner'
            )
            
        except FileNotFoundError:
            print("Warning TMDB data not foumd. Only CF will be available")
            tmdb_features_df = None
        
        links_df['tmdbId'] = pd.to_numeric(links_df['tmdbId'], errors='coerce').astype(float)
        self.movies_df = self.movies_df.merge(links_df[['movieId', 'tmdbId']], on='movieId', how='left')

        if tmdb_features_df is not None:
            required_cols = ['tmdbId', 'genres', 'keywords', 'cast', 'crew', 'overview']
            feature_subset = tmdb_features_df[[col for col in required_cols if col in tmdb_features_df.columns]].copy()
            
            self.movies_features = self.movies_df.merge(
                feature_subset,
                on='tmdbId',
                how='left',
                suffixes=('_ml', '_tmdb')
            )

            self.movies_features.dropna(subset=['genres_tmdb', 'keywords', 'cast', 'crew'], inplace=True)

        else:
            self.movies_features = self.movies_df.copy()

        self.movies_df.set_index('movieId', inplace=True)
        
        if 'movieId' in self.movies_features.columns:
            self.movies_features.set_index('movieId', inplace=True)
        print("Data loaded Successfully")

    def _clean_features(self, x):
        if isinstance(x, str):
            try:
                features = ast.literal_eval(x)
                if isinstance(features, list):
                    return [i['name'].lower().replace(" ", "") for i in features][:3]
            except:
                pass
        return []
    
    def _get_director(self, x):
        if isinstance(x, str):
            try:
                for i in ast.literal_eval(x):
                    if i['job'] == 'Director':
                        return i['name'].lower().replace(" ", "")
            except:
                pass
        return ""
    
    def create_user_item_matrix(self):
        self.R_df = self.ratings_df.pivot(
            index = 'userId',
            columns = 'movieId',
            values = 'rating'
        ).fillna(0)
        print("User-Item Matrix Created")

    def calculate_cf_similarity(self):
        R_matrix = self.R_df.values
        item_similarity = cosine_similarity(R_matrix.T)
        self.item_sim_df = pd.DataFrame(
            item_similarity,
            index = self.R_df.columns,
            columns = self.R_df.columns
        )
        print("Item Similarity (CF) Matrix Calculated")
    
    def calculate_content_similarity(self):
        if self.movies_features is None or 'genres_tmdb' not in self.movies_features.columns:
            print("Content features not available. Skipping Content Similarity Calculations")
            self.content_sim_df = pd.DataFrame()
            return 
        print("Calculating Content Similarity...")

        feature_df = self.movies_features.copy()

        CONTENT_FEATURES = ['genres_tmdb', 'keywords', 'cast', 'crew']
        for feature in CONTENT_FEATURES:
            feature_df[feature] = feature_df[feature].fillna('')
        
        CLEAN_FEATURES = ['genres_tmdb', 'keywords', 'cast']
        for feature in CLEAN_FEATURES:
            feature_df[feature] = feature_df[feature].apply(self._clean_features)
            
        feature_df['director'] = feature_df['crew'].apply(self._get_director)

        def create_soup(x):
            return " ".join(x['genres_tmdb']) + ' ' + ' '.join(x['keywords']) + ' ' + ' '.join(x['cast']) + ' ' + x['director']
        
        feature_df['soup'] = feature_df.apply(create_soup, axis=1).fillna('')

        tfidf = TfidfVectorizer(stop_words='english')
        tfidf_matrix = tfidf.fit_transform(feature_df['soup'])

        content_similarity = cosine_similarity(tfidf_matrix)

        self.content_sim_df = pd.DataFrame(
            content_similarity,
            index=feature_df.index,
            columns=feature_df.index
        )
        print("Content Similartity (CB) Matrix calculated")

    def save_matrices(self):

        if not os.path.exists(MODELS_DIR): os.makedirs(MODELS_DIR)
        joblib.dump(self.item_sim_df, MODELS_DIR + 'item_sim_df.pkl')
        joblib.dump(self.content_sim_df, MODELS_DIR + 'content_sim_df.pkl')
        print(f"Similarity matrices saved to {MODELS_DIR}")

    def generate_recommendations(self, movie_id, method='item_based', W_CF=0.6, top_k=10):

        W_CB = 1.0 - W_CF

        if movie_id not in self.movies_df.index:
            return pd.DataFrame({'title': ['Movie ID not found.'], 'Score': [0.0]})
        
        cf_scores = self.item_sim_df.get(movie_id)
        cb_scores = self.content_sim_df.get(movie_id)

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

        recommended_movies = self.movies_df.loc[top_similar_items.index].copy()
        recommended_movies['Score'] = top_similar_items.values

        return recommended_movies[['title', 'Score']]


if __name__ == '__main__':
    import os
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR)

    engine = HybridFilteringEngine()
    engine.load_data()
    engine.create_user_item_matrix()
    engine.calculate_cf_similarity()
    engine.calculate_content_similarity()
    engine.save_matrices()