# Hybrid Movie Recommendation System

A simple command-line movie recommendation project built with Python and `pandas`.

This project recommends movies by combining:

- Content-based filtering: finds movies that share genres with the input movie
- Collaborative filtering idea: ranks those similar movies using average rating and number of ratings

The result is a lightweight, explainable hybrid recommender that is easy to run and understand.

## Project Overview

The recommender loads two CSV datasets:

- `data/movies.csv`
- `data/ratings.csv`

It then:

1. Cleans and validates the data
2. Aggregates movie ratings
3. Merges movie metadata with rating statistics
4. Finds movies with similar genres
5. Sorts them by community feedback
6. Returns the top recommendations with explanations

## Features

- Command-line interface for interactive recommendations
- Explainable recommendations with shared genres and rating strength
- Dataset summary display
- Input validation and error handling
- Example function call for demonstration/testing

## Project Structure

```text
movie_recommender/
|-- data/
|   |-- movies.csv
|   `-- ratings.csv
|-- main.py
|-- recommender.py
`-- README.md
```

## Main Files

- `main.py`: Runs the CLI and prints dataset info and recommendations
- `recommender.py`: Contains the `HybridMovieRecommender` class and recommendation logic
- `data/movies.csv`: Movie titles and genres
- `data/ratings.csv`: User ratings for movies

## How the Recommendation Works

### 1. Content-Based Filtering

The system first finds movies that share at least one genre with the input movie.

Example:

- If the input movie is in `Adventure|Animation|Children|Comedy|Fantasy`
- The recommender keeps movies that match one or more of those genres

### 2. Collaborative Filtering Concept

After finding similar movies by genre, the system ranks them using:

- `avg_rating`
- `rating_count`

This helps prioritize movies that are both relevant and well-rated by many users.

### 3. Explainability

Each recommendation includes a short explanation such as:

`Shared genres: Adventure, Comedy, Fantasy. Strong community score: 4.23/5 from 142 ratings.`

## Requirements

- Python 3.10+ recommended
- `pandas`

Install dependency with:

```bash
pip install pandas
```

If you are using a virtual environment, activate it first and then install `pandas`.

## How to Run the Project

From the project root folder:

```bash
cd movie_recommender
python main.py
```

You will see dataset information first, and then the program will ask for a movie name.

## Example Run

### Command

```bash
python main.py
```

### Example Input

```text
Toy Story
```

### Example Output

```text
Dataset Info
----------------------------------------
Movies rows            : 9742
Ratings rows           : 100836
Unique movies (movies) : 9742
Unique movies (ratings): 9724
Unique users           : 610

Hybrid Movie Recommendation System
Type a movie title and get top 5 recommendations.

Enter movie name: Toy Story

Top recommendations for: Toy Story
======================================================================
1. Dr. Strangelove or: How I Learned to Stop Worrying and Love the Bomb (1964)
   Rating: 4.27 | Votes: 97
   Genres: Comedy|War
   Why: Shared genres: Comedy. Strong community score: 4.27/5 from 97 ratings.

2. Princess Bride, The (1987)
   Rating: 4.23 | Votes: 142
   Genres: Action|Adventure|Comedy|Fantasy|Romance
   Why: Shared genres: Adventure, Comedy, Fantasy. Strong community score: 4.23/5 from 142 ratings.
```

The exact output may vary slightly depending on the dataset and filters used.

## Program Flow

When `main.py` runs:

1. It creates a `HybridMovieRecommender`
2. Loads `movies.csv` and `ratings.csv`
3. Prepares the merged recommendation dataset
4. Prints dataset statistics
5. Accepts a movie title from the user
6. Returns the top 5 recommendations

## Recommender Class

The main class is:

```python
HybridMovieRecommender
```

Important methods:

- `load_data()` loads and validates both CSV files
- `aggregate_ratings()` calculates average rating and rating count for each movie
- `merge_data()` combines movie details with rating stats
- `prepare()` runs the full setup pipeline
- `recommend_movies(movie_title, top_n=5)` returns recommendations
- `get_dataset_info()` returns dataset statistics

## Example Function Call in Code

You can also use the recommender directly in Python:

```python
from pathlib import Path
from recommender import HybridMovieRecommender

base_dir = Path(__file__).resolve().parent

recommender = HybridMovieRecommender(
    movies_path=base_dir / "data" / "movies.csv",
    ratings_path=base_dir / "data" / "ratings.csv",
)

recommender.prepare()
result = recommender.recommend_movies("Toy Story", top_n=5)
print(result)
```

## Error Handling

The project handles common problems such as:

- Missing dataset files
- Empty CSV files
- Missing required columns
- Invalid movie title input
- No recommendations found after filtering

## Default Recommendation Settings

- Default number of recommendations shown in CLI: `5`
- Default minimum rating count for candidate movies: `50`

This minimum rating threshold helps reduce weak recommendations from rarely rated movies.

## Possible Improvements

- Add fuzzy title matching suggestions
- Build a web interface using Flask or Streamlit
- Add cosine similarity using genre vectors or TF-IDF
- Add user-personalized recommendations
- Export results to CSV or JSON

## Summary

This project is a clean and practical example of a hybrid movie recommendation system. It is suitable for:

- academic mini projects
- recommender system demonstrations
- Python and data analysis practice
- explainable AI or ML coursework examples
