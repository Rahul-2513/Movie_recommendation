"""Core hybrid movie recommendation logic.

This module implements a lightweight and explainable hybrid recommender:
1) Content-based concept: filter movies that share genres with the input movie.
2) Collaborative concept: rank those candidates by community feedback
   (average rating + number of ratings).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

import pandas as pd


@dataclass
class DatasetInfo:
    """Small container for dataset summary details."""

    movies_rows: int
    ratings_rows: int
    unique_movies_in_movies: int
    unique_movies_in_ratings: int
    unique_users: int


class HybridMovieRecommender:
    """Simple, explainable hybrid movie recommender.

    Hybrid strategy:
    - Content-based filtering: keep movies sharing at least one genre.
    - Collaborative filtering concept: prioritize by avg_rating and rating_count.
    """

    def __init__(
        self,
        movies_path: str | Path,
        ratings_path: str | Path,
        default_min_rating_count: int = 50,
    ) -> None:
        self.movies_path = Path(movies_path)
        self.ratings_path = Path(ratings_path)
        self.default_min_rating_count = default_min_rating_count

        self.movies_df: Optional[pd.DataFrame] = None
        self.ratings_df: Optional[pd.DataFrame] = None
        self.rating_stats_df: Optional[pd.DataFrame] = None
        self.movies_with_ratings_df: Optional[pd.DataFrame] = None

    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load datasets and apply basic cleaning.

        Returns:
            Tuple of cleaned (movies_df, ratings_df).

        Raises:
            FileNotFoundError: If one or both CSV files are missing.
            ValueError: If required columns are missing or data becomes empty.
        """
        if not self.movies_path.exists():
            raise FileNotFoundError(f"Movies dataset not found: {self.movies_path}")
        if not self.ratings_path.exists():
            raise FileNotFoundError(f"Ratings dataset not found: {self.ratings_path}")

        movies_df = pd.read_csv(self.movies_path)
        ratings_df = pd.read_csv(self.ratings_path)

        if movies_df.empty:
            raise ValueError(
                "movies.csv is empty (header-only or no rows). Add movie rows with movieId,title,genres."
            )
        if ratings_df.empty:
            raise ValueError(
                "ratings.csv is empty (header-only or no rows). Add rating rows with userId,movieId,rating,timestamp."
            )

        required_movie_cols = {"movieId", "title", "genres"}
        required_rating_cols = {"userId", "movieId", "rating", "timestamp"}

        missing_movie_cols = required_movie_cols - set(movies_df.columns)
        missing_rating_cols = required_rating_cols - set(ratings_df.columns)

        if missing_movie_cols:
            raise ValueError(
                "movies.csv is missing required columns: "
                + ", ".join(sorted(missing_movie_cols))
            )
        if missing_rating_cols:
            raise ValueError(
                "ratings.csv is missing required columns: "
                + ", ".join(sorted(missing_rating_cols))
            )

        # Keep only rows with critical identifiers and fields.
        movies_df = movies_df.dropna(subset=["movieId", "title", "genres"]).copy()
        ratings_df = ratings_df.dropna(subset=["userId", "movieId", "rating"]).copy()

        # Treat blank strings as missing values before type normalization.
        movies_df["title"] = movies_df["title"].astype(str).str.strip()
        movies_df["genres"] = movies_df["genres"].astype(str).str.strip()
        movies_df = movies_df[(movies_df["title"] != "") & (movies_df["genres"] != "")]

        ratings_df["rating"] = pd.to_numeric(ratings_df["rating"], errors="coerce")
        ratings_df["movieId"] = pd.to_numeric(ratings_df["movieId"], errors="coerce")
        ratings_df["userId"] = pd.to_numeric(ratings_df["userId"], errors="coerce")
        movies_df["movieId"] = pd.to_numeric(movies_df["movieId"], errors="coerce")

        movies_df = movies_df.dropna(subset=["movieId"]).copy()
        ratings_df = ratings_df.dropna(subset=["userId", "movieId", "rating"]).copy()

        if movies_df.empty:
            raise ValueError("movies.csv has no valid rows after cleaning.")
        if ratings_df.empty:
            raise ValueError("ratings.csv has no valid rows after cleaning.")

        # Normalize data types for stable merges and sorting.
        movies_df["movieId"] = movies_df["movieId"].astype(int)
        movies_df["title"] = movies_df["title"].astype(str).str.strip()
        movies_df["genres"] = movies_df["genres"].astype(str).str.strip()

        ratings_df["movieId"] = ratings_df["movieId"].astype(int)
        ratings_df["userId"] = ratings_df["userId"].astype(int)
        ratings_df["rating"] = ratings_df["rating"].astype(float)

        self.movies_df = movies_df
        self.ratings_df = ratings_df
        return movies_df, ratings_df

    def get_dataset_info(self) -> DatasetInfo:
        """Return basic dataset information for quick inspection."""
        self._ensure_loaded()
        assert self.movies_df is not None
        assert self.ratings_df is not None

        return DatasetInfo(
            movies_rows=len(self.movies_df),
            ratings_rows=len(self.ratings_df),
            unique_movies_in_movies=self.movies_df["movieId"].nunique(),
            unique_movies_in_ratings=self.ratings_df["movieId"].nunique(),
            unique_users=self.ratings_df["userId"].nunique(),
        )

    def aggregate_ratings(self) -> pd.DataFrame:
        """Aggregate ratings by movieId into avg_rating and rating_count."""
        self._ensure_loaded()
        assert self.ratings_df is not None

        grouped = self.ratings_df.groupby("movieId").agg({"rating": ["mean", "count"]})
        grouped.columns = ["avg_rating", "rating_count"]

        rating_stats_df = grouped.reset_index()
        rating_stats_df["avg_rating"] = rating_stats_df["avg_rating"].round(3)

        self.rating_stats_df = rating_stats_df
        return rating_stats_df

    def merge_data(self) -> pd.DataFrame:
        """Merge movie metadata with rating statistics."""
        self._ensure_loaded()
        if self.rating_stats_df is None:
            self.aggregate_ratings()

        assert self.movies_df is not None
        assert self.rating_stats_df is not None

        merged = self.movies_df.merge(self.rating_stats_df, on="movieId", how="left")

        # Remove movies that have no rating stats.
        merged = merged.dropna(subset=["avg_rating", "rating_count"]).copy()
        merged["rating_count"] = merged["rating_count"].astype(int)

        if merged.empty:
            raise ValueError("No movies with ratings found after merge.")

        self.movies_with_ratings_df = merged
        return merged

    def prepare(self) -> None:
        """Complete one-time pipeline setup: load, aggregate, and merge."""
        self.load_data()
        self.aggregate_ratings()
        self.merge_data()

    def recommend_movies(
        self,
        movie_title: str,
        top_n: int = 5,
        min_rating_count: Optional[int] = None,
    ) -> pd.DataFrame:
        """Return top movie recommendations for the given title.

        Args:
            movie_title: Movie title provided by user.
            top_n: Number of recommendations to return.
            min_rating_count: Minimum votes required for candidate movies.

        Returns:
            DataFrame with top recommendations and explanation text.

        Raises:
            ValueError: For movie-not-found and no-recommendation situations.
        """
        self._ensure_prepared()
        assert self.movies_with_ratings_df is not None

        if min_rating_count is None:
            min_rating_count = self.default_min_rating_count

        input_row = self._find_movie_by_title(movie_title)
        if input_row is None:
            raise ValueError(f"Movie not found: '{movie_title}'")

        input_movie_id = int(input_row["movieId"])
        input_genres = self._parse_genres(str(input_row["genres"]))

        if not input_genres:
            raise ValueError("Input movie has no valid genre information.")

        candidates = self.movies_with_ratings_df.copy()
        candidates["shared_genres"] = candidates["genres"].apply(
            lambda g: self._shared_genres(input_genres, self._parse_genres(str(g)))
        )

        # Content-based filtering: keep only movies sharing at least one genre.
        candidates = candidates[candidates["shared_genres"].str.len() > 0]

        # Remove the same movie to avoid recommending itself.
        candidates = candidates[candidates["movieId"] != input_movie_id]

        if candidates.empty:
            raise ValueError("No recommendations found with matching genres.")

        # Collaborative concept: keep sufficiently voted movies.
        candidates = candidates[candidates["rating_count"] >= int(min_rating_count)]

        if candidates.empty:
            raise ValueError(
                "No recommendations found after applying minimum rating-count filter."
            )

        candidates = candidates.sort_values(
            by=["avg_rating", "rating_count"],
            ascending=[False, False],
        )

        result = candidates.head(top_n).copy()
        result["explanation"] = result.apply(
            lambda row: self.explain_recommendation(row, input_genres), axis=1
        )

        return result[
            [
                "movieId",
                "title",
                "genres",
                "avg_rating",
                "rating_count",
                "explanation",
            ]
        ]

    def explain_recommendation(self, movie: pd.Series, input_genres: Set[str]) -> str:
        """Explain why a movie was recommended in simple academic terms."""
        candidate_genres = self._parse_genres(str(movie["genres"]))
        common = sorted(input_genres.intersection(candidate_genres))
        common_text = ", ".join(common[:3]) if common else "similar genre profile"

        return (
            f"Shared genres: {common_text}. "
            f"Strong community score: {float(movie['avg_rating']):.2f}/5 "
            f"from {int(movie['rating_count'])} ratings."
        )

    def _find_movie_by_title(self, movie_title: str) -> Optional[pd.Series]:
        """Find movie by case-insensitive exact title match."""
        assert self.movies_df is not None

        normalized = movie_title.strip().lower()
        if not normalized:
            return None

        exact_matches = self.movies_df[
            self.movies_df["title"].str.lower() == normalized
        ]
        if not exact_matches.empty:
            return exact_matches.iloc[0]

        # Helpful fallback: first partial title match.
        partial_matches = self.movies_df[
            self.movies_df["title"].str.lower().str.contains(normalized, regex=False)
        ]
        if not partial_matches.empty:
            return partial_matches.iloc[0]

        return None

    @staticmethod
    def _parse_genres(genres_text: str) -> Set[str]:
        """Convert 'Action|Comedy' into a normalized set of genres."""
        if not genres_text:
            return set()
        parts = [g.strip() for g in genres_text.split("|") if g.strip() and g != "(no genres listed)"]
        return set(parts)

    @staticmethod
    def _shared_genres(input_genres: Set[str], candidate_genres: Set[str]) -> str:
        """Return a readable shared genre string for debugging/explainability."""
        common = sorted(input_genres.intersection(candidate_genres))
        return "|".join(common)

    def _ensure_loaded(self) -> None:
        if self.movies_df is None or self.ratings_df is None:
            raise ValueError("Data not loaded. Call load_data() or prepare() first.")

    def _ensure_prepared(self) -> None:
        if self.movies_with_ratings_df is None:
            raise ValueError(
                "Recommender is not prepared. Call prepare() before requesting recommendations."
            )
