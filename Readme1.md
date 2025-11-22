
# 🎬 Hybrid Recommender System (CF + Content)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/downloads/release/python-390/)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://streamlit.io/)

## ✨ Project Summary

This project implements a robust **Hybrid Movie Recommendation System** designed to outperform traditional single-method models. It combines **Item-Based Collaborative Filtering (CF)**, which analyzes user behavior, with **Content-Based Filtering (CB)**, which analyzes movie features (TMDB metadata).

The application is deployed via Streamlit, offering a transparent interface where users can dynamically compare the results of the CF, CB, and Hybrid strategies, even adjusting the weighting coefficients of the combined model.

---

## ⚙️ Technical Architecture

The architecture is split into a **Model Layer** (offline processing) and a **Presentation Layer** (online deployment).

| File/Directory | Layer | Function | Description |
| :--- | :--- | :--- | :--- |
| `recommender_engine.py` | Model | **Offline Builder** | Handles data processing, TMDB mapping, feature vectorization, and generating the two core similarity matrices (`.pkl` artifacts). |
| `app.py` | Presentation | **Frontend/App** | Loads the saved matrices, handles user input, executes the unified recommendation logic, and displays results using Streamlit. |
| `evaluation_metrics.py` | Model/Testing | **Validation** | Contains functions for calculating key performance indicators (e.g., RMSE, Precision@K), adding professional credibility. |
| `data/` | Data Storage | Input Data | Holds all necessary raw data files (must be manually downloaded). |
| `models/` | **Artifacts** | Model Storage | Stores the generated model files (`.pkl`). **This directory is created by the script but is explicitly ignored by Git to prevent repository bloat.** |

---

## 🚀 Getting Started

### Prerequisites

You must have Python 3.8+ installed.

### Step 1: Clone the Repository and Install Dependencies

Clone the project and use the committed **`requirements.txt`** file to install all necessary packages.

```bash
git clone [https://github.com/Sid-1905/Hybrid-Collaborative-Filtering-Recommender.git](https://github.com/Sid-1905/Hybrid-Collaborative-Filtering-Recommender.git)
cd Hybrid-Collaborative-Filtering-Recommender

# Install all project dependencies
pip install -r requirements.txt
````

### Step 2: Data Acquisition (Crucial\!)

This project relies on merging two separate datasets. **You must download the required files from the links below and place them into the `data/` directory.**

#### Required Datasets:

1.  **MovieLens Data (User Interactions):**

      * **Source:** [MovieLens Dataset (Kaggle)](https://www.kaggle.com/datasets/jneupane12/movielens?select=movies.csv)
      * **Files Needed:** You must extract and place `ratings.csv`, `movies.csv`, and `links.csv` from the MovieLens zip file.

2.  **TMDB Data (Content Features):**

      * **Source:** [TMDB 5000 Movie Dataset (Kaggle)](https://www.kaggle.com/datasets/lnhtrn476/tmdb-5000-movie-dataset?select=tmdb_5000_movies.csv)
      * **Files Needed:**
          * The content file must be **renamed** to `tmdb_movies.csv`.
          * The credits file must be **renamed** to `tmdb_credits.csv`.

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

Execute the engine script. This step processes the raw data and saves the two required similarity matrices to the **`models/`** folder.

```bash
python recommender_engine.py
# The large model artifacts (*.pkl) are now ready for the app.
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

