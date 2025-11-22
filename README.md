
-----

# 🎬 Hybrid Collaborative Filtering Recommender

## 🌟 Project Overview

This project implements a sophisticated **Hybrid Recommendation System** by combining two core methodologies: **Item-Based Collaborative Filtering (CF)** and **Content-Based Filtering (CB)**.

The application is deployed via Streamlit, allowing for dynamic comparison of the CF, CB, and weighted Hybrid strategies.

-----

## 🛠️ Architecture and Technology Stack

  * **Core Logic:** Python (Pandas, NumPy)
  * **Modeling:** Scikit-learn (`TfidfVectorizer`, `cosine_similarity`)
  * **Deployment:** Streamlit
  * **Data Sources:** MovieLens (user interactions) and TMDB (content features)

| File | Role | Description |
| :--- | :--- | :--- |
| `recommender_engine.py` | **Model Builder** | Performs data loading, mapping, feature extraction, and pre-calculates the CF and Content Similarity matrices. |
| `app.py` | **Streamlit App** | Loads the saved matrices, handles user input, executes the hybrid logic, and displays the results. |
| `data/` | **Input Data** | Directory where raw data files must be placed. |

-----

## 🚀 Getting Started

### Prerequisites

  * Python 3.8+
  * Dependencies installed via `pip install -r requirements.txt`.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Sid-1905/Hybrid-Collaborative-Filtering-Recommender.git
cd Hybrid-Collaborative-Filtering-Recommender
```

### Step 2: Data Acquisition (Crucial\!)

This project relies on merging two separate datasets. **You must download the required files from the links below and place them into the `data/` directory.**

#### Required Datasets:

1.  **MovieLens Data (User Interactions):**

      * **Source:** [MovieLens Dataset (Kaggle)](https://www.kaggle.com/datasets/jneupane12/movielens?select=movies.csv)
      * **Files Needed:** You must extract and place `ratings.csv`, `movies.csv`, and **`links.csv`** from the MovieLens zip file.

2.  **TMDB Data (Content Features):**

      * **Source:** [TMDB 5000 Movie Dataset (Kaggle)](https://www.kaggle.com/datasets/lnhtrn476/tmdb-5000-movie-dataset?select=tmdb_5000_movies.csv)
      * **Files Needed:**
          * The content file must be renamed to **`tmdb_movies.csv`**.
          * The credits file must be renamed to **`tmdb_credits.csv`**.

**Ensure your `data/` directory contains all five required files:**

```
project-root/
└── data/
    ├── ratings.csv
    ├── movies.csv
    ├── links.csv
    ├── tmdb_movies.csv
    └── tmdb_credits.csv
```

### Step 3: Build the Hybrid Model

Execute the engine script to process the raw data, map the MovieLens IDs to TMDB features, and calculate the two similarity matrices.

```bash
python recommender_engine.py
# Matrices are saved to the 'models/' folder.
```

### Step 4: Run the Streamlit Application

Launch the live application:

```bash
streamlit run app.py
```

Access the application at the local URL provided by the terminal (typically `http://localhost:8501`).

-----

## ⚖️ License

This project is licensed under the **MIT License**.