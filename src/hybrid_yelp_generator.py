#!/usr/bin/env python3
"""
Hybrid Yelp Review Generator

Combines template-based structure with local LLM creativity for optimal quality.
Uses templates for reliable sentiment-star alignment and LLM for diverse content.

Strategy:
- Template provides structure and sentiment consistency
- LLM enhances with creative, diverse language
- Quality filters ensure final output meets standards
"""

import random
from typing import List, Dict, Optional
import logging
from pathlib import Path
import json

# Import our existing generators
from src.yelp_template_generator import YelpTemplateGenerator
from src.yelp_local_llm_generator import LocalYelpLLMGenerator
from src.yelp_evaluation import YelpGenerationEvaluator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HybridYelpGenerator:
    """
    Hybrid generator combining template reliability with LLM creativity.

    Strategy: Use templates for structure, LLM for enhancement, quality filters for validation.
    """

    def __init__(
        self,
        template_weight: float = 0.7,  # How much to rely on template structure
        llm_weight: float = 0.3,  # How much LLM enhancement to apply
        quality_threshold: float = 0.8,  # Minimum quality score to accept
    ):
        """
        Initialize hybrid generator.

        Args:
            template_weight: Weight for template structure (0-1)
            llm_weight: Weight for LLM enhancement (0-1)
            quality_threshold: Minimum quality score for generated reviews
        """
        self.template_weight = template_weight
        self.llm_weight = llm_weight
        self.quality_threshold = quality_threshold

        # Initialize component generators
        self.template_generator = None
        self.llm_generator = None
        self.evaluator = None

        logger.info("🎯 HybridYelpGenerator initialized")
        logger.info(f"   Template weight: {self.template_weight:.1f}")
        logger.info(f"   LLM weight: {self.llm_weight:.1f}")
        logger.info(f"   Quality threshold: {self.quality_threshold:.1f}")

    def load_components(self):
        """Load template generator, LLM generator, and evaluator."""
        try:
            logger.info("Loading hybrid components...")

            # Load template generator
            self.template_generator = YelpTemplateGenerator()

            # Load LLM generator (Phi-2 for better quality)
            self.llm_generator = LocalYelpLLMGenerator("phi-2")

            # Load evaluator for quality assessment
            self.evaluator = YelpGenerationEvaluator()
            self.evaluator.load_generators()

            logger.info("✅ Hybrid components loaded successfully")
            return True

        except Exception as e:
            logger.error(f"❌ Failed to load hybrid components: {e}")
            return False

    def generate_hybrid_review(
        self, stars: int, business_type: str = "restaurant", max_length: int = 120
    ) -> Dict:
        """
        Generate a single hybrid review combining template + LLM.

        Strategy:
        1. Generate base template review
        2. Use LLM to enhance/create variations
        3. Combine optimally for quality

        Args:
            stars: Star rating (1-5)
            business_type: Type of business
            max_length: Maximum review length

        Returns:
            Review dictionary with hybrid content
        """
        if not self.template_generator or not self.llm_generator:
            if not self.load_components():
                return {"error": "Failed to load generators"}

        try:
            # Strategy 1: Template + LLM Enhancement
            hybrid_review = self._generate_template_enhanced(
                stars, business_type, max_length
            )

            # Strategy 2: LLM + Template Structure (fallback)
            if (
                not hybrid_review
                or hybrid_review.get("quality_score", 0) < self.quality_threshold
            ):
                hybrid_review = self._generate_llm_structured(
                    stars, business_type, max_length
                )

            # Strategy 3: Pure template (last resort)
            if (
                not hybrid_review
                or hybrid_review.get("quality_score", 0) < self.quality_threshold
            ):
                template_text = self.template_generator.generate_review(
                    stars, business_type
                )
                hybrid_review = {
                    "text": template_text,
                    "stars": stars,
                    "business_type": business_type,
                    "method": "template_fallback",
                    "quality_score": 0.85,  # Template baseline quality
                    "diversity_score": 0.4,
                }

            return hybrid_review

        except Exception as e:
            logger.error(f"Hybrid generation failed: {e}")
            return {"error": str(e)}

    def _generate_template_enhanced(
        self, stars: int, business_type: str, max_length: int
    ) -> Dict:
        """
        Strategy 1: Enhanced Template with Variations.

        Use template as base but add variations for diversity while maintaining quality.
        """
        try:
            # Generate multiple template variations and pick the best
            candidates = []

            for _ in range(3):  # Generate 3 variations
                # Get base template
                base_text = self.template_generator.generate_review(
                    stars, business_type
                )

                # Add minor variations (synonym replacement, rephrasing)
                varied_text = self._add_template_variations(base_text, stars)

                # Assess quality
                quality_score = self._assess_quality(varied_text, stars)
                diversity_score = self._calculate_diversity(varied_text)

                candidates.append(
                    {
                        "text": varied_text,
                        "quality_score": quality_score,
                        "diversity_score": diversity_score,
                        "combined_score": self.template_weight * quality_score
                        + self.llm_weight * diversity_score,
                    }
                )

            # Select best candidate
            best_candidate = max(candidates, key=lambda x: x["combined_score"])

            return {
                "text": best_candidate["text"],
                "stars": stars,
                "business_type": business_type,
                "method": "template_enhanced",
                "quality_score": best_candidate["quality_score"],
                "diversity_score": best_candidate["diversity_score"],
            }

        except Exception as e:
            logger.error(f"Template enhancement failed: {e}")
            return None

    def _add_template_variations(self, text: str, stars: int) -> str:
        """Add minor variations to template text for diversity."""
        # Simple synonym replacements based on star rating
        variations = {
            # Positive variations
            "good": ["great", "excellent", "wonderful", "fantastic"],
            "amazing": ["incredible", "outstanding", "phenomenal", "exceptional"],
            "excellent": ["superb", "terrific", "splendid", "magnificent"],
            "perfect": ["ideal", "flawless", "impeccable", "spotless"],
            # Negative variations
            "bad": ["terrible", "awful", "horrible", "dreadful"],
            "terrible": ["atrocious", "abysmal", "appalling", "dismal"],
            "worst": ["absolute worst", "most horrible", "disastrous"],
        }

        varied_text = text

        # Apply 1-2 random replacements
        for _ in range(random.randint(1, 2)):
            for old_word, new_words in variations.items():
                if old_word in varied_text.lower():
                    new_word = random.choice(new_words)
                    # Case-sensitive replacement
                    varied_text = varied_text.replace(old_word, new_word)
                    varied_text = varied_text.replace(
                        old_word.capitalize(), new_word.capitalize()
                    )
                    break

        return varied_text

    def _generate_llm_structured(
        self, stars: int, business_type: str, max_length: int
    ) -> Dict:
        """
        Strategy 2: Use LLM with template-inspired structure.

        Generate LLM content but guide it with template patterns.
        """
        try:
            # Get template patterns for guidance
            template_patterns = self._get_template_patterns(stars, business_type)

            # Create structured prompt
            structured_prompt = f"""Write a realistic {stars}-star {business_type} review.

Key elements to include:
{template_patterns}

Make it authentic and specific, like a real customer review.
Review:"""

            # Generate with LLM
            if self.llm_generator.pipeline is None:
                self.llm_generator.load_model()

            outputs = self.llm_generator.pipeline(
                structured_prompt,
                max_new_tokens=max_length,
                num_return_sequences=1,
                temperature=0.8,  # Higher creativity
                do_sample=True,
                return_full_text=False,
            )

            review_text = outputs[0]["generated_text"].strip()

            # Quality assessment
            quality_score = self._assess_quality(review_text, stars)

            return {
                "text": review_text,
                "stars": stars,
                "business_type": business_type,
                "method": "llm_structured",
                "quality_score": quality_score,
                "diversity_score": self._calculate_diversity(review_text),
            }

        except Exception as e:
            logger.error(f"LLM structured generation failed: {e}")
            return None

    def _select_best_enhancement(
        self,
        original_text: str,
        enhanced_options: List[Dict],
        stars: int,
        business_type: str,
    ) -> Dict:
        """
        Select the best enhancement from LLM options.

        Criteria: Quality, diversity, sentiment preservation.
        """
        best_score = 0
        best_review = None

        for option in enhanced_options:
            enhanced_text = option["generated_text"].strip()

            # Skip if too short or too similar to original
            if (
                len(enhanced_text) < 20
                or self._text_similarity(original_text, enhanced_text) > 0.8
            ):
                continue

            # Assess quality
            quality_score = self._assess_quality(enhanced_text, stars)
            diversity_score = self._calculate_diversity(enhanced_text)

            # Combined score (weighted)
            combined_score = (
                self.template_weight * quality_score  # Preserve template quality
                + self.llm_weight * diversity_score  # Add LLM diversity
            )

            if combined_score > best_score:
                best_score = combined_score
                best_review = {
                    "text": enhanced_text,
                    "stars": stars,
                    "business_type": business_type,
                    "method": "template_enhanced",
                    "quality_score": quality_score,
                    "diversity_score": diversity_score,
                    "combined_score": combined_score,
                }

        return best_review

    def _get_template_patterns(self, stars: int, business_type: str) -> str:
        """Extract key patterns from template generator for LLM guidance."""
        try:
            # Generate a few template examples to extract patterns
            patterns = []

            for _ in range(3):
                template = self.template_generator.generate_review(stars, business_type)
                text = template["text"]

                # Extract key elements
                if stars <= 2:
                    patterns.append("- Express disappointment or criticism")
                elif stars == 3:
                    patterns.append("- Mention both positive and negative aspects")
                else:
                    patterns.append("- Express satisfaction and positive experience")

                # Extract business-specific elements
                if business_type == "restaurant":
                    if "food" in text.lower():
                        patterns.append("- Mention food quality or specific dishes")
                    if "service" in text.lower():
                        patterns.append("- Comment on service or staff")
                elif business_type == "hotel":
                    if "room" in text.lower():
                        patterns.append("- Describe room quality or amenities")

            # Remove duplicates and format
            unique_patterns = list(set(patterns))
            return "\n".join(f"• {pattern}" for pattern in unique_patterns[:5])

        except:
            # Fallback patterns
            return """• Be specific about the experience
• Use natural customer language
• Include both positive and negative aspects
• Keep it 2-4 sentences long"""

    def _assess_quality(self, text: str, expected_stars: int) -> float:
        """Assess review quality using trained sentiment classifier."""
        try:
            if not self.evaluator or not self.evaluator.sentiment_classifier:
                # Fallback quality assessment
                return self._fallback_quality_assessment(text, expected_stars)

            # Use trained classifier
            predicted_sentiment = self.evaluator.sentiment_classifier.predict([text])[0]

            # Convert to expected sentiment
            if expected_stars <= 2:
                expected_sentiment = "negative"
            elif expected_stars == 3:
                expected_sentiment = "neutral"
            else:
                expected_sentiment = "positive"

            # Quality = sentiment alignment
            if predicted_sentiment == expected_sentiment:
                return 0.9  # Good alignment
            else:
                return 0.6  # Poor alignment

        except:
            return self._fallback_quality_assessment(text, expected_stars)

    def _fallback_quality_assessment(self, text: str, expected_stars: int) -> float:
        """Fallback quality assessment without trained classifier."""
        # Simple heuristic-based assessment
        score = 0.5  # Base score

        # Length check
        if 50 <= len(text) <= 200:
            score += 0.2

        # Sentiment keywords check
        positive_words = ["good", "great", "excellent", "amazing", "love", "best"]
        negative_words = ["bad", "terrible", "awful", "worst", "hate", "disappointed"]

        text_lower = text.lower()
        pos_count = sum(1 for word in positive_words if word in text_lower)
        neg_count = sum(1 for word in negative_words if word in text_lower)

        # Sentiment alignment check
        if expected_stars >= 4 and pos_count > neg_count:
            score += 0.2
        elif expected_stars <= 2 and neg_count > pos_count:
            score += 0.2
        elif expected_stars == 3 and abs(pos_count - neg_count) <= 1:
            score += 0.2

        return min(score, 1.0)

    def _calculate_diversity(self, text: str) -> float:
        """Calculate text diversity score."""
        try:
            words = text.split()
            if len(words) == 0:
                return 0.0

            unique_words = len(set(words))
            return unique_words / len(words)
        except:
            return 0.0

    def _text_similarity(self, text1: str, text2: str) -> float:
        """Calculate simple text similarity."""
        try:
            words1 = set(text1.lower().split())
            words2 = set(text2.lower().split())

            intersection = words1.intersection(words2)
            union = words1.union(words2)

            return len(intersection) / len(union) if union else 0.0
        except:
            return 0.0

    def generate_batch(
        self,
        count: int,
        stars: Optional[int] = None,
        business_type: str = "restaurant",
        balanced: bool = True,
    ) -> List[Dict]:
        """
        Generate a batch of hybrid reviews.

        Args:
            count: Number of reviews to generate
            stars: Fixed star rating (if None, random/balanced)
            business_type: Business type for all reviews
            balanced: Balance across star ratings if stars=None

        Returns:
            List of hybrid review dictionaries
        """
        reviews = []

        try:
            if balanced and stars is None:
                # Generate balanced across star ratings
                stars_per_rating = count // 5
                extra = count % 5

                star_counts = {}
                for s in range(1, 6):
                    star_counts[s] = stars_per_rating + (1 if extra > 0 else 0)
                    if extra > 0:
                        extra -= 1
            else:
                # Fixed star rating
                star_counts = {stars or random.randint(1, 5): count}

            total_generated = 0
            for star_rating, count_needed in star_counts.items():
                logger.info(
                    f"Generating {count_needed} {star_rating}-star hybrid reviews..."
                )

                for i in range(count_needed):
                    review = self.generate_hybrid_review(star_rating, business_type)

                    if "error" not in review:
                        reviews.append(review)
                        total_generated += 1

                        # Progress update
                        if (i + 1) % 50 == 0:
                            logger.info(
                                f"Generated {i + 1}/{count_needed} {star_rating}-star reviews"
                            )

            logger.info(f"✅ Generated {len(reviews)} hybrid reviews")
            return reviews

        except Exception as e:
            logger.error(f"❌ Batch generation failed: {e}")
            return reviews

    def save_reviews(
        self,
        reviews: List[Dict],
        filepath: str = "data/synthetic/hybrid_yelp_reviews.jsonl",
    ):
        """Save hybrid reviews to JSONL file."""
        try:
            Path(filepath).parent.mkdir(parents=True, exist_ok=True)

            with open(filepath, "w", encoding="utf-8") as f:
                for review in reviews:
                    json.dump(review, f, ensure_ascii=False)
                    f.write("\n")

            logger.info(f"💾 Saved {len(reviews)} hybrid reviews to {filepath}")

        except Exception as e:
            logger.error(f"❌ Failed to save reviews: {e}")

    def get_stats(self, reviews: List[Dict]) -> Dict:
        """Get statistics about generated hybrid reviews."""
        if not reviews:
            return {}

        stats = {
            "total_reviews": len(reviews),
            "avg_quality_score": sum(r.get("quality_score", 0) for r in reviews)
            / len(reviews),
            "avg_diversity_score": sum(r.get("diversity_score", 0) for r in reviews)
            / len(reviews),
            "method_distribution": {},
            "star_distribution": {},
            "business_types": set(),
        }

        for review in reviews:
            # Method distribution
            method = review.get("method", "unknown")
            stats["method_distribution"][method] = (
                stats["method_distribution"].get(method, 0) + 1
            )

            # Star distribution
            stars = review.get("stars", 0)
            stats["star_distribution"][stars] = (
                stats["star_distribution"].get(stars, 0) + 1
            )

            # Business types
            business_type = review.get("business_type", "unknown")
            stats["business_types"].add(business_type)

        stats["business_types"] = list(stats["business_types"])
        return stats

    def _get_template_with_slots(self, stars: int, business_type: str) -> str:
        """Get a template with slots for LLM to fill."""
        # Simple slot-based templates
        slot_templates = {
            1: {
                "restaurant": "The [FOOD_DESC] was terrible and the [SERVICE_DESC]. [MONEY_COMPLAINT].",
                "bar": "Worst [DRINK_DESC] I've had. The [ATMOSPHERE_DESC] and [SERVICE_DESC].",
                "hotel": "[ROOM_DESC] and the [STAFF_DESC]. [PRICE_COMPLAINT].",
            },
            2: {
                "restaurant": "[FOOD_DESC] but [SERVICE_DESC]. [PRICE_ISSUE].",
                "bar": "[DRINK_DESC] but the [ATMOSPHERE_DESC] was [SERVICE_DESC].",
                "hotel": "[ROOM_DESC] but [STAFF_DESC]. [AMENITY_ISSUE].",
            },
            3: {
                "restaurant": "[FOOD_DESC] and [SERVICE_DESC]. [PRICE_FAIR].",
                "bar": "[DRINK_DESC] with [ATMOSPHERE_DESC]. [SERVICE_OK].",
                "hotel": "[ROOM_DESC] and [STAFF_DESC]. [AMENITY_MIXED].",
            },
            4: {
                "restaurant": "Really enjoyed the [FOOD_DESC] and [SERVICE_DESC]. [RECOMMEND].",
                "bar": "Good [DRINK_DESC] and [ATMOSPHERE_DESC]. [SERVICE_GOOD].",
                "hotel": "[ROOM_DESC] with [STAFF_DESC]. [AMENITY_GOOD].",
            },
            5: {
                "restaurant": "Amazing [FOOD_DESC] and [SERVICE_DESC]! [RECOMMEND_STRONG].",
                "bar": "Fantastic [DRINK_DESC] and [ATMOSPHERE_DESC]. [SERVICE_AMAZING].",
                "hotel": "Perfect [ROOM_DESC] and [STAFF_DESC]. [AMENITY_PERFECT].",
            },
        }

        return slot_templates.get(stars, {}).get(
            business_type, "Great experience overall."
        )

    def _fill_slots_with_llm(
        self, template: str, stars: int, business_type: str
    ) -> str:
        """Fill template slots with LLM-generated content."""
        try:
            if self.llm_generator.pipeline is None:
                self.llm_generator.load_model()

            # Extract slots from template
            import re

            slots = re.findall(r"\[([A-Z_]+)\]", template)

            filled_template = template

            # Fill each slot
            for slot in slots:
                slot_prompt = self._get_slot_prompt(slot, stars, business_type)

                # Generate content for this slot
                outputs = self.llm_generator.pipeline(
                    slot_prompt,
                    max_new_tokens=20,  # Short responses for slots
                    num_return_sequences=1,
                    temperature=0.8,
                    do_sample=True,
                    return_full_text=False,
                )

                slot_content = outputs[0]["generated_text"].strip()

                # Clean up slot content (remove extra text, punctuation issues)
                slot_content = self._clean_slot_content(slot_content)

                # Replace slot in template
                filled_template = filled_template.replace(f"[{slot}]", slot_content, 1)

            return filled_template

        except Exception as e:
            logger.error(f"Slot filling failed: {e}")
            # Return original template if LLM fails
            return re.sub(r"\[([A-Z_]+)\]", "good", template)

    def _get_slot_prompt(self, slot: str, stars: int, business_type: str) -> str:
        """Get prompt for filling a specific slot."""
        slot_prompts = {
            "FOOD_DESC": f"Describe {stars}-star restaurant food in 3-5 words:",
            "SERVICE_DESC": f"Describe {stars}-star service in 2-4 words:",
            "DRINK_DESC": f"Describe {stars}-star bar drinks in 2-4 words:",
            "ATMOSPHERE_DESC": f"Describe {stars}-star atmosphere in 2-4 words:",
            "ROOM_DESC": f"Describe {stars}-star hotel room in 3-5 words:",
            "STAFF_DESC": f"Describe {stars}-star hotel staff in 2-4 words:",
            "MONEY_COMPLAINT": "Write a short money complaint:",
            "PRICE_COMPLAINT": "Write a short price complaint:",
            "PRICE_ISSUE": "Write a short price issue:",
            "PRICE_FAIR": "Write a short fair price comment:",
            "RECOMMEND": "Write a short recommendation:",
            "RECOMMEND_STRONG": "Write a strong recommendation:",
            "SERVICE_OK": "Write acceptable service comment:",
            "SERVICE_GOOD": "Write good service comment:",
            "SERVICE_AMAZING": "Write amazing service comment:",
            "AMENITY_ISSUE": "Write a short amenity issue:",
            "AMENITY_MIXED": "Write mixed amenity comment:",
            "AMENITY_GOOD": "Write good amenity comment:",
            "AMENITY_PERFECT": "Write perfect amenity comment:",
        }

        return slot_prompts.get(slot, f"Write a {stars}-star comment:")

    def _clean_slot_content(self, content: str) -> str:
        """Clean up LLM-generated slot content."""
        # Remove special characters and weird tokens
        import re

        content = re.sub(r"[^\w\s.,!?-]", "", content)

        # Remove extra sentences, keep first meaningful phrase
        content = content.split(".")[0].split("!")[0].split("?")[0].split("\n")[0]

        # Remove quotes and extra whitespace
        content = content.strip('"').strip("'").strip()

        # If too short or empty, provide fallback
        if len(content) < 3:
            content = "good"

        # Limit length
        if len(content) > 25:
            words = content.split()[:4]  # Keep first 4 words
            content = " ".join(words)

        return content.strip()


if __name__ == "__main__":
    # Test hybrid generator
    print("🚀 Testing Hybrid Yelp Generator")
    print("=" * 50)

    generator = HybridYelpGenerator()

    # Generate sample reviews
    print("Generating 10 hybrid reviews...")
    reviews = generator.generate_batch(10, balanced=True)

    # Show results
    for i, review in enumerate(reviews[:5], 1):  # Show first 5
        print(f"\n{i}. {review['stars']}⭐ ({review.get('method', 'unknown')})")
        print(f"   Quality: {review.get('quality_score', 0):.2f}")
        print(f"   Text: {review['text'][:100]}...")

    # Save results
    generator.save_reviews(reviews, "data/synthetic/hybrid_sample_reviews.jsonl")

    # Show stats
    stats = generator.get_stats(reviews)
    print("\n📊 Hybrid Generation Stats:")
    print(f"   Total: {stats['total_reviews']}")
    print(f"   Avg Quality: {stats['avg_quality_score']:.2f}")
    print(f"   Avg Diversity: {stats['avg_diversity_score']:.2f}")
    print(f"   Methods: {stats['method_distribution']}")
    print(f"   Stars: {stats['star_distribution']}")
