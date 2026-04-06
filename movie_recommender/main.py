"""Command-line interface for the hybrid movie recommender."""

from __future__ import annotations

from pathlib import Path

from recommender import HybridMovieRecommender


def print_dataset_info(recommender: HybridMovieRecommender) -> None:
    """Display concise dataset statistics for the lab report/demo."""
    info = recommender.get_dataset_info()
    print("\nDataset Info")
    print("-" * 40)
    print(f"Movies rows            : {info.movies_rows}")
    print(f"Ratings rows           : {info.ratings_rows}")
    print(f"Unique movies (movies) : {info.unique_movies_in_movies}")
    print(f"Unique movies (ratings): {info.unique_movies_in_ratings}")
    print(f"Unique users           : {info.unique_users}")


def print_recommendations(movie_title: str, recommendations) -> None:
    """Print recommendations in a clear academic-friendly format."""
    print(f"\nTop recommendations for: {movie_title}")
    print("=" * 70)

    for idx, row in enumerate(recommendations.itertuples(index=False), start=1):
        print(f"{idx}. {row.title}")
        print(f"   Rating: {row.avg_rating:.2f} | Votes: {row.rating_count}")
        print(f"   Genres: {row.genres}")
        print(f"   Why: {row.explanation}")


def build_recommender() -> HybridMovieRecommender:
    """Create and prepare recommender from local data folder."""
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data"

    recommender = HybridMovieRecommender(
        movies_path=data_dir / "movies.csv",
        ratings_path=data_dir / "ratings.csv",
    )
    recommender.prepare()
    return recommender


def run_cli() -> None:
    """Run interactive CLI for movie recommendations."""
    recommender = build_recommender()
    print_dataset_info(recommender)

    print("\nHybrid Movie Recommendation System")
    print("Type a movie title and get top 5 recommendations.")

    movie_title = input("\nEnter movie name: ").strip()
    if not movie_title:
        print("No movie title entered. Exiting.")
        return

    recommendations = recommender.recommend_movies(movie_title=movie_title, top_n=5)
    print_recommendations(movie_title, recommendations)


def example_function_call() -> None:
    """Show the required academic example call in executable form."""
    recommender = build_recommender()
    demo_result = recommender.recommend_movies("Toy Story", top_n=5)

    print("\nExample test input: recommend_movies(\"Toy Story\")")
    print("Example output format:")
    print_recommendations("Toy Story", demo_result)


if __name__ == "__main__":
    try:
        run_cli()
    except FileNotFoundError as exc:
        print(f"Dataset issue: {exc}")
        print("Ensure data/movies.csv and data/ratings.csv are present.")
    except ValueError as exc:
        print(f"Input/Data issue: {exc}")
    except Exception as exc:  # Broad catch for classroom demo resilience.
        print(f"Unexpected error: {exc}")
