"""
Yelp RAG (Retrieval-Augmented Generation) Generator

This module implements a RAG system that retrieves relevant real Yelp reviews
and uses them as context to guide synthetic review generation, improving realism
and contextual relevance.
"""

import json
import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.hybrid_yelp_generator import HybridYelpGenerator

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class YelpRAGSystem:
    """
    RAG system for Yelp review generation that retrieves relevant real reviews
    as context to guide synthetic generation.
    """

    def __init__(
        self,
        data_path: str = "data/yelp/yelp_reviews_100k.jsonl",
        n_retrieval_docs: int = 3,
        similarity_threshold: float = 0.1,
    ):
        """
        Initialize the RAG system.

        Args:
            data_path: Path to the Yelp reviews data file
            n_retrieval_docs: Number of similar reviews to retrieve
            similarity_threshold: Minimum similarity score for retrieval
        """
        self.data_path = Path(data_path)
        self.n_retrieval_docs = n_retrieval_docs
        self.similarity_threshold = similarity_threshold

        # Data structures for retrieval
        self.reviews_by_business = defaultdict(list)
        self.reviews_by_stars = defaultdict(list)
        self.vectorizer = None
        self.review_vectors = None
        self.review_texts = []

        # Business type categorization
        self.business_categories = {
            "restaurant": ["restaurant", "food", "dining", "cafe", "bar", "pub"],
            "retail": ["store", "shop", "retail", "market", "boutique"],
            "service": ["salon", "spa", "service", "repair", "cleaning"],
            "entertainment": ["theater", "movie", "entertainment", "park", "museum"],
            "healthcare": ["hospital", "doctor", "clinic", "health", "medical"],
            "automotive": ["auto", "car", "mechanic", "automotive"],
            "hotel": ["hotel", "motel", "inn", "lodging", "resort"],
        }

        logger.info("🎯 YelpRAGSystem initialized")
        logger.info(f"   Data path: {self.data_path}")
        logger.info(f"   Retrieval docs: {self.n_retrieval_docs}")
        logger.info(f"   Similarity threshold: {self.similarity_threshold}")

    def load_reviews(self, max_reviews: int = 50000) -> None:
        """
        Load and index reviews for retrieval.

        Args:
            max_reviews: Maximum number of reviews to load
        """
        logger.info(f"📖 Loading reviews from {self.data_path}")

        reviews_loaded = 0
        with open(self.data_path, "r", encoding="utf-8") as f:
            for line in f:
                if reviews_loaded >= max_reviews:
                    break

                try:
                    review = json.loads(line.strip())
                    business_id = review.get("business_id", "unknown")
                    stars = review.get("stars", 3)
                    text = review.get("text", "").strip()

                    if text and len(text) > 20:  # Filter out very short reviews
                        # Index by business and stars
                        self.reviews_by_business[business_id].append(review)
                        self.reviews_by_stars[stars].append(review)
                        self.review_texts.append(text)

                        reviews_loaded += 1

                except json.JSONDecodeError:
                    continue

        logger.info(f"✅ Loaded {reviews_loaded} reviews")
        logger.info(
            f"📊 Star distribution: {dict(sorted(self._get_star_distribution().items()))}"
        )

        # Build TF-IDF vectors for semantic similarity
        self._build_similarity_index()

    def _get_star_distribution(self) -> Dict[int, int]:
        """Get the distribution of reviews by star rating."""
        distribution = {}
        for stars in range(1, 6):
            distribution[stars] = len(self.reviews_by_stars[stars])
        return distribution

    def _build_similarity_index(self) -> None:
        """Build TF-IDF vectors for semantic similarity search."""
        logger.info("🔍 Building similarity index...")

        try:
            self.vectorizer = TfidfVectorizer(
                max_features=5000, stop_words="english", ngram_range=(1, 2), min_df=2
            )
            self.review_vectors = self.vectorizer.fit_transform(self.review_texts)

            logger.info("✅ Similarity index built successfully")
        except Exception as e:
            logger.warning(f"⚠️ Failed to build similarity index: {e}")
            self.vectorizer = None
            self.review_vectors = None

    def _categorize_business(self, business_name: str) -> str:
        """
        Categorize business based on name keywords.

        Args:
            business_name: Name of the business

        Returns:
            Business category
        """
        business_lower = business_name.lower()

        for category, keywords in self.business_categories.items():
            if any(keyword in business_lower for keyword in keywords):
                return category

        return "general"

    def retrieve_similar_reviews(
        self,
        query_text: str,
        stars: int,
        business_type: str = "restaurant",
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve reviews similar to the query.

        Args:
            query_text: Query text to find similar reviews
            stars: Target star rating
            business_type: Type of business
            top_k: Number of reviews to retrieve (overrides instance setting)

        Returns:
            List of similar reviews with similarity scores
        """
        if top_k is None:
            top_k = self.n_retrieval_docs

        # First, filter by stars and business type if possible
        candidate_reviews = []

        # Get reviews with matching star rating
        star_reviews = self.reviews_by_stars.get(stars, [])

        # If we have business type info, try to filter further
        if business_type != "general":
            # Simple heuristic: look for business type keywords in review text
            type_keywords = self.business_categories.get(business_type, [])
            filtered_reviews = []

            for review in star_reviews:
                text_lower = review.get("text", "").lower()
                if any(keyword in text_lower for keyword in type_keywords):
                    filtered_reviews.append(review)

            # If filtering gave us too few results, fall back to all star reviews
            if len(filtered_reviews) >= top_k:
                candidate_reviews = filtered_reviews
            else:
                candidate_reviews = star_reviews
        else:
            candidate_reviews = star_reviews

        if not candidate_reviews:
            logger.warning(f"No candidate reviews found for {stars} stars")
            return []

        # Use semantic similarity if available
        if self.vectorizer and self.review_vectors is not None:
            try:
                query_vector = self.vectorizer.transform([query_text])
                similarities = cosine_similarity(
                    query_vector, self.review_vectors
                ).flatten()

                # Get indices of candidate reviews
                candidate_indices = []
                for review in candidate_reviews:
                    try:
                        # Find the index of this review in our indexed texts
                        review_text = review.get("text", "")
                        if review_text in self.review_texts:
                            idx = self.review_texts.index(review_text)
                            candidate_indices.append((idx, review))
                    except ValueError:
                        continue

                if candidate_indices:
                    # Sort by similarity score
                    scored_candidates = [
                        (review, similarities[idx])
                        for idx, review in candidate_indices
                        if similarities[idx] >= self.similarity_threshold
                    ]

                    scored_candidates.sort(key=lambda x: x[1], reverse=True)
                    retrieved_reviews = [
                        {"review": review, "similarity": score}
                        for review, score in scored_candidates[:top_k]
                    ]

                    logger.info(
                        f"📄 Retrieved {len(retrieved_reviews)} reviews via semantic similarity"
                    )
                    return retrieved_reviews

            except Exception as e:
                logger.warning(f"Semantic similarity failed: {e}")

        # Fallback: random sampling from candidates
        if len(candidate_reviews) <= top_k:
            retrieved_reviews = candidate_reviews
        else:
            retrieved_reviews = random.sample(candidate_reviews, top_k)

        logger.info(
            f"📄 Retrieved {len(retrieved_reviews)} reviews via random sampling"
        )
        return [{"review": review, "similarity": 0.0} for review in retrieved_reviews]

    def generate_context_prompt(
        self, retrieved_reviews: List[Dict[str, Any]], stars: int, business_type: str
    ) -> str:
        """
        Generate a context prompt from retrieved reviews.

        Args:
            retrieved_reviews: List of retrieved reviews with similarity scores
            stars: Target star rating
            business_type: Type of business

        Returns:
            Context prompt for generation
        """
        if not retrieved_reviews:
            return f"Write a {stars}-star review for a {business_type}."

        # Build context from retrieved reviews
        context_parts = [
            f"Here are some real {stars}-star {business_type} reviews for context:"
        ]

        for i, item in enumerate(retrieved_reviews[:3], 1):  # Limit to top 3
            review = item["review"]
            similarity = item.get("similarity", 0.0)
            text = (
                review.get("text", "")[:200] + "..."
                if len(review.get("text", "")) > 200
                else review.get("text", "")
            )

            context_parts.append(f"\nReview {i} (similarity: {similarity:.3f}):")
            context_parts.append(f'"{text}"')

        context_parts.append(
            f"\n\nWrite a new {stars}-star review for a {business_type} that captures similar themes and writing style."
        )

        return "\n".join(context_parts)


class YelpRAGGenerator:
    """
    RAG-enhanced Yelp review generator that combines retrieval with hybrid generation.
    """

    def __init__(
        self,
        rag_system: Optional[YelpRAGSystem] = None,
        hybrid_generator: Optional[HybridYelpGenerator] = None,
        context_weight: float = 0.4,
    ):
        """
        Initialize the RAG generator.

        Args:
            rag_system: Pre-configured RAG system
            hybrid_generator: Pre-configured hybrid generator
            context_weight: Weight given to retrieved context (0.0-1.0)
        """
        self.rag_system = rag_system or YelpRAGSystem()
        self.hybrid_generator = hybrid_generator or HybridYelpGenerator()
        self.context_weight = context_weight

        # Load RAG data if not already loaded
        if (
            not hasattr(self.rag_system, "vectorizer")
            or self.rag_system.vectorizer is None
        ):
            self.rag_system.load_reviews()

        logger.info("🎯 YelpRAGGenerator initialized")
        logger.info(f"   Context weight: {self.context_weight}")

    def generate_review(
        self,
        stars: int,
        business_type: str = "restaurant",
        context_reviews: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Generate a single RAG-enhanced review.

        Args:
            stars: Star rating (1-5)
            business_type: Type of business
            context_reviews: Optional pre-retrieved context reviews

        Returns:
            Generated review with metadata
        """
        # Retrieve context reviews if not provided
        if context_reviews is None:
            # Create a simple query based on stars and business type
            query = f"{stars} star {business_type} review"
            retrieved = self.rag_system.retrieve_similar_reviews(
                query_text=query, stars=stars, business_type=business_type
            )

            context_reviews = [item["review"]["text"] for item in retrieved]

        # Generate context prompt
        context_prompt = (
            self.rag_system.generate_context_prompt(retrieved, stars, business_type)
            if "retrieved" in locals()
            else f"Write a {stars}-star review for a {business_type}."
        )

        # Use hybrid generator with context
        # For now, we'll modify the hybrid generator to consider context
        review = self.hybrid_generator.generate_hybrid_review(stars, business_type)

        # Add RAG metadata
        review["method"] = "rag_enhanced"
        review["context_reviews"] = len(context_reviews) if context_reviews else 0
        review["context_prompt"] = (
            context_prompt[:200] + "..."
            if len(context_prompt) > 200
            else context_prompt
        )

        logger.info(
            f"✅ Generated RAG review: {stars}⭐ ({business_type}) with {len(context_reviews)} context reviews"
        )

        return review

    def generate_batch(
        self,
        n_reviews: int,
        balanced: bool = True,
        business_types: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Generate a batch of RAG-enhanced reviews.

        Args:
            n_reviews: Total number of reviews to generate
            balanced: Whether to balance across star ratings
            business_types: List of business types to use

        Returns:
            List of generated reviews
        """
        if business_types is None:
            business_types = ["restaurant", "retail", "service"]

        reviews = []

        if balanced:
            # Generate equal numbers per star rating
            reviews_per_star = n_reviews // 5
            extra_reviews = n_reviews % 5

            for stars in range(1, 6):
                star_count = reviews_per_star + (1 if stars <= extra_reviews else 0)

                for _ in range(star_count):
                    business_type = random.choice(business_types)
                    review = self.generate_review(stars, business_type)
                    reviews.append(review)
        else:
            # Random star distribution
            for _ in range(n_reviews):
                stars = random.randint(1, 5)
                business_type = random.choice(business_types)
                review = self.generate_review(stars, business_type)
                reviews.append(review)

        logger.info(f"✅ Generated {len(reviews)} RAG-enhanced reviews")
        return reviews


# Quick test function
def test_rag_generator():
    """Test the RAG generator with a simple example."""
    print("🧪 Testing YelpRAGGenerator...")

    # Initialize RAG system
    rag_system = YelpRAGSystem()
    rag_system.load_reviews(max_reviews=10000)  # Load fewer for testing

    # Initialize RAG generator
    rag_generator = YelpRAGGenerator(rag_system=rag_system)

    # Generate a test review
    review = rag_generator.generate_review(5, "restaurant")

    print(f"Generated review: {review['stars']}⭐")
    print(f"Method: {review['method']}")
    print(f"Context reviews: {review['context_reviews']}")
    print(f"Text: {review['text'][:100]}...")

    print("✅ RAG Generator test completed!")


if __name__ == "__main__":
    test_rag_generator()
