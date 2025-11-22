import numpy as np
from sklearn.metrics import root_mean_squared_error

def calculate_rmse(actual_ratings, predicted_ratings):
    return root_mean_squared_error(actual_ratings, predicted_ratings)

def calculate_precision_at_k(recommendations, test_ratings, k=10, relevance_threshold=4.0):
    precisions = []
    for user_id, recs in recommendations.items():
        user_test = test_ratings[test_ratings['userId'] == user_id]
        relevant_items = user_test[user_test['rating'] >= relevance_threshold]['movieId'].tolist()
        if not relevant_items:
            continue

        hit_count = sum(1 for movie_id in recs[:k] if movie_id in relevant_items)

        precision = hit_count / k
        precisions.append(precision)

    return np.mean(precisions) if precisions else 0.0