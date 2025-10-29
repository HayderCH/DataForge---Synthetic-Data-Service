#!/usr/bin/env python3
"""
Yelp Data Loading and Preprocessing Utilities

This module provides utilities for loading, preprocessing, and managing
the 100K Yelp review sample for DataForge synthetic data generation.
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import re
from tqdm import tqdm


class YelpDataLoader:
    """
    Handles loading and basic preprocessing of Yelp review data.
    """

    def __init__(self, data_path: str = "data/yelp/yelp_reviews_100k.jsonl"):
        """
        Initialize the data loader.

        Args:
            data_path: Path to the JSONL file containing Yelp reviews
        """
        self.data_path = Path(data_path)
        self._data: Optional[pd.DataFrame] = None

    def load_sample(
        self, n_samples: Optional[int] = None, random_state: int = 42
    ) -> pd.DataFrame:
        """
        Load the Yelp review sample into a pandas DataFrame.

        Args:
            n_samples: Number of samples to load (None for all)
            random_state: Random seed for reproducible sampling

        Returns:
            DataFrame with review data
        """
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_path}")

        print(f"📖 Loading Yelp reviews from {self.data_path}")

        reviews = []
        with open(self.data_path, "r", encoding="utf-8") as f:
            for line in tqdm(f, desc="Loading reviews"):
                try:
                    review = json.loads(line.strip())
                    reviews.append(review)
                except json.JSONDecodeError as e:
                    print(f"⚠️  Skipping malformed review: {e}")
                    continue

        # Convert to DataFrame
        df = pd.DataFrame(reviews)

        # Basic data validation
        required_cols = ["text", "stars", "review_id"]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        # Convert stars to int for consistency
        df["stars"] = df["stars"].astype(int)

        # Sample if requested
        if n_samples and n_samples < len(df):
            df = df.sample(n=n_samples, random_state=random_state).reset_index(
                drop=True
            )
            print(f"🎯 Sampled {n_samples} reviews")

        print(f"✅ Loaded {len(df):,} reviews")
        print(
            f"📊 Star distribution: {df['stars'].value_counts().sort_index().to_dict()}"
        )

        self._data = df
        return df

    @property
    def data(self) -> pd.DataFrame:
        """Get the loaded data, loading it if necessary."""
        if self._data is None:
            self.load_sample()
        return self._data

    def get_reviews_by_stars(self, stars: int) -> pd.DataFrame:
        """
        Get all reviews with a specific star rating.

        Args:
            stars: Star rating (1-5)

        Returns:
            DataFrame filtered by star rating
        """
        if stars not in range(1, 6):
            raise ValueError("Stars must be between 1 and 5")

        return self.data[self.data["stars"] == stars]

    def get_sample_statistics(self) -> Dict:
        """Get comprehensive statistics about the loaded data."""
        if self._data is None:
            self.load_sample()

        df = self._data

        stats = {
            "total_reviews": len(df),
            "star_distribution": df["stars"].value_counts().sort_index().to_dict(),
            "text_length_stats": {
                "mean": df["text"].str.len().mean(),
                "median": df["text"].str.len().median(),
                "min": df["text"].str.len().min(),
                "max": df["text"].str.len().max(),
                "std": df["text"].str.len().std(),
            },
            "date_range": (
                {
                    "earliest": pd.to_datetime(df["date"]).min(),
                    "latest": pd.to_datetime(df["date"]).max(),
                }
                if "date" in df.columns
                else None
            ),
        }

        return stats


class YelpDataPreprocessor:
    """
    Handles text preprocessing and feature extraction for Yelp reviews.
    """

    def __init__(self):
        # Common contractions for expansion
        self.contractions = {
            "can't": "cannot",
            "won't": "will not",
            "n't": " not",
            "'re": " are",
            "'s": " is",
            "'d": " would",
            "'ll": " will",
            "'t": " not",
            "'ve": " have",
            "'m": " am",
        }

        # Food and service related keywords for categorization
        self.food_keywords = {
            "food",
            "dish",
            "meal",
            "menu",
            "appetizer",
            "entree",
            "dessert",
            "drink",
            "beverage",
            "wine",
            "beer",
            "cocktail",
            "coffee",
            "tea",
            "breakfast",
            "lunch",
            "dinner",
            "brunch",
            "snack",
        }

        self.service_keywords = {
            "service",
            "waiter",
            "waitress",
            "server",
            "staff",
            "manager",
            "hostess",
            "bartender",
            "chef",
            "cook",
            "kitchen",
        }

    def clean_text(self, text: str) -> str:
        """
        Clean and normalize review text.

        Args:
            text: Raw review text

        Returns:
            Cleaned text
        """
        if not isinstance(text, str):
            return ""

        # Convert to lowercase
        text = text.lower()

        # Expand contractions
        for contraction, expansion in self.contractions.items():
            text = text.replace(contraction, expansion)

        # Remove extra whitespace
        text = re.sub(r"\s+", " ", text).strip()

        # Remove URLs
        text = re.sub(r"http\S+|www\S+", "", text)

        # Remove excessive punctuation
        text = re.sub(r"[^\w\s.,!?-]", "", text)

        return text

    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract additional features from review text.

        Args:
            df: DataFrame with 'text' column

        Returns:
            DataFrame with additional feature columns
        """
        print("🔍 Extracting features from reviews...")

        # Copy to avoid modifying original
        df = df.copy()

        # Basic text features
        df["text_length"] = df["text"].str.len()
        df["word_count"] = df["text"].str.split().str.len()
        df["sentence_count"] = df["text"].str.count("[.!?]")

        # Clean text
        df["clean_text"] = df["text"].apply(self.clean_text)

        # Sentiment indicators (simple keyword-based)
        df["has_positive_words"] = df["clean_text"].str.contains(
            r"\b(great|amazing|excellent|wonderful|fantastic|delicious|best|love)\b",
            case=False,
            regex=True,
        )
        df["has_negative_words"] = df["clean_text"].str.contains(
            r"\b(terrible|awful|horrible|worst|hate|disgusting|gross|bad|slow)\b",
            case=False,
            regex=True,
        )

        # Category indicators
        df["mentions_food"] = df["clean_text"].apply(
            lambda x: any(word in x for word in self.food_keywords)
        )
        df["mentions_service"] = df["clean_text"].apply(
            lambda x: any(word in x for word in self.service_keywords)
        )

        # Exclamation and question marks (emotion indicators)
        df["exclamation_count"] = df["text"].str.count("!")
        df["question_count"] = df["text"].str.count(r"\?")

        print("✅ Feature extraction complete")
        return df

    def get_business_categories(self, df: pd.DataFrame) -> pd.Series:
        """
        Extract business type categories from review text.

        Args:
            df: DataFrame with review text

        Returns:
            Series with inferred business categories
        """
        categories = []

        for text in df["clean_text"]:
            text_lower = text.lower()

            if any(
                word in text_lower
                for word in ["restaurant", "food", "menu", "dish", "chef"]
            ):
                categories.append("restaurant")
            elif any(
                word in text_lower
                for word in ["bar", "drink", "beer", "wine", "cocktail"]
            ):
                categories.append("bar")
            elif any(
                word in text_lower for word in ["coffee", "cafe", "tea", "bakery"]
            ):
                categories.append("cafe")
            elif any(
                word in text_lower for word in ["hotel", "motel", "inn", "resort"]
            ):
                categories.append("hotel")
            elif any(
                word in text_lower for word in ["store", "shop", "market", "mall"]
            ):
                categories.append("retail")
            else:
                categories.append("other")

        return pd.Series(categories, index=df.index)


def create_train_test_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    stratify_by: str = "stars",
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create stratified train/test split maintaining star rating distribution.

    Args:
        df: Input DataFrame
        test_size: Proportion for test set
        stratify_by: Column to stratify by
        random_state: Random seed

    Returns:
        Tuple of (train_df, test_df)
    """
    from sklearn.model_selection import train_test_split

    train_df, test_df = train_test_split(
        df, test_size=test_size, stratify=df[stratify_by], random_state=random_state
    )

    print(f"📊 Train/test split: {len(train_df):,} train, {len(test_df):,} test")
    print(
        f"   Train distribution: {train_df[stratify_by].value_counts().sort_index().to_dict()}"
    )
    print(
        f"   Test distribution: {test_df[stratify_by].value_counts().sort_index().to_dict()}"
    )

    return train_df, test_df


if __name__ == "__main__":
    # Example usage
    loader = YelpDataLoader()
    data = loader.load_sample(n_samples=1000)  # Load small sample for testing

    preprocessor = YelpDataPreprocessor()
    processed_data = preprocessor.extract_features(data)

    print("\n📊 Sample processed data:")
    print(
        processed_data[["stars", "text_length", "word_count", "mentions_food"]].head()
    )

    # Create train/test split
    train_data, test_data = create_train_test_split(processed_data)
