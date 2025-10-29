#!/usr/bin/env python3
"""
Template-Based Yelp Review Generator

This module generates synthetic Yelp reviews using predefined templates
with placeholders for realistic customer feedback. Serves as the baseline
generator before moving to LLM-based approaches.
"""

import random
import re
from typing import Dict, List, Optional, Union
from pathlib import Path
import json


class YelpTemplateGenerator:
    """
    Generates synthetic Yelp reviews using template-based approach.

    Templates are organized by star rating and business type for
    realistic review generation.
    """

    def __init__(self, templates_file: Optional[str] = None):
        """
        Initialize the template generator.

        Args:
            templates_file: Path to custom templates JSON file
        """
        self.templates = self._load_default_templates()

        if templates_file and Path(templates_file).exists():
            self._load_custom_templates(templates_file)

        # Placeholder fillers for realistic content
        self.fillers = self._initialize_fillers()

    def _load_default_templates(self) -> Dict:
        """Load the default set of review templates."""
        return {
            1: {  # 1-star reviews (negative)
                "restaurant": [
                    "Terrible experience at {restaurant_name}. {food_issue} and {service_issue}. {money_waste}. Never again.",
                    "Worst {meal_type} I've ever had. {food_description} and the {service_description}. {price_complaint}.",
                    "{wait_time} wait for {cold_food}. {service_fail}. Complete disappointment.",
                    "{restaurant_name} used to be good, but now {decline_reason}. {specific_complaint}. Avoid at all costs.",
                ],
                "bar": [
                    "Overpriced drinks and {service_issue}. {atmosphere_complaint}. Not worth the {price} for a {drink}.",
                    "{bar_name} is a joke. {drink_quality} and {staff_attitude}. {crowd_issue}.",
                    "Dirty place with {service_fail}. {drink_complaint}. Regret coming here.",
                ],
                "cafe": [
                    "{coffee_quality} and {service_issue}. {price_complaint} for such {quality_level} service.",
                    "Waited {wait_time} for {drink} that tasted like {bad_taste}. {atmosphere_complaint}.",
                ],
                "hotel": [
                    "Nightmare stay at {hotel_name}. {room_issue} and {staff_issue}. {price_complaint}.",
                    "{dirty_condition} room with {amenity_fail}. {service_complaint}. Never booking again.",
                ],
                "retail": [
                    "{service_issue} and {product_issue}. {price_complaint}. {recommendation_avoid}.",
                    "Worst shopping experience. {staff_attitude} and {store_condition}. Complete waste of time.",
                ],
            },
            2: {  # 2-star reviews (mostly negative)
                "restaurant": [
                    "Not impressed with {restaurant_name}. {food_mediocre} but {service_okay}. {price_concern}.",
                    "{food_hit_miss}. {service_description}. Might try again but not sure.",
                    "Decent location but {food_issue} and {service_issue}. {price_assessment}.",
                ],
                "bar": [
                    "Average bar with {drink_quality} drinks. {service_mixed}. {atmosphere_neutral}.",
                    "Nothing special. {drink_okay} but {service_issue}. {price_concern}.",
                ],
                "cafe": [
                    "{coffee_mediocre} and {service_description}. {atmosphere_comment}. {price_assessment}."
                ],
                "hotel": [
                    "Basic hotel with {room_description}. {staff_neutral}. {amenity_comment}. {price_value}."
                ],
                "retail": [
                    "Okay store but {service_issue} and {product_mixed}. {price_assessment}."
                ],
            },
            3: {  # 3-star reviews (neutral/mixed)
                "restaurant": [
                    "Average {meal_type} at {restaurant_name}. {food_mixed} and {service_mixed}. {price_fair}.",
                    "Not bad, not great. {food_description} with {service_description}. {atmosphere_comment}.",
                    "{food_hit_miss}. {service_okay}. {price_assessment}. Could be better.",
                ],
                "bar": [
                    "Decent bar for {occasion}. {drink_quality} and {service_description}. {atmosphere_comment}.",
                    "Middle of the road. {drink_mixed} with {staff_neutral}. {price_fair}.",
                ],
                "cafe": [
                    "Okay cafe with {coffee_quality} coffee. {service_description}. {atmosphere_comment}."
                ],
                "hotel": [
                    "Standard hotel stay. {room_description} and {staff_description}. {amenity_comment}."
                ],
                "retail": [
                    "Average shopping experience. {service_description} and {product_mixed}. {price_fair}."
                ],
            },
            4: {  # 4-star reviews (mostly positive)
                "restaurant": [
                    "Great experience at {restaurant_name}! {food_positive} and {service_good}. {recommendation}.",
                    "Really enjoyed the {meal_type}. {food_description} with {service_description}. {price_value}.",
                    "{food_excellent} and {service_excellent}. {atmosphere_positive}. Highly recommend!",
                ],
                "bar": [
                    "Solid bar with {drink_quality} drinks. {service_good} and {atmosphere_positive}.",
                    "Good spot for {occasion}. {drink_excellent} and {staff_friendly}. {price_fair}.",
                ],
                "cafe": [
                    "Nice cafe with {coffee_excellent} coffee. {service_good}. {atmosphere_positive}."
                ],
                "hotel": [
                    "Good hotel with {room_positive} rooms. {staff_friendly}. {amenity_good}."
                ],
                "retail": [
                    "Pleasant shopping experience. {service_good} and {product_good}. {price_value}."
                ],
            },
            5: {  # 5-star reviews (very positive)
                "restaurant": [
                    "Absolutely amazing! {food_excellent} and {service_excellent}. {restaurant_name} is a must-visit!",
                    "Best {meal_type} ever! {food_description} with {service_perfect}. {atmosphere_amazing}.",
                    "Outstanding experience! {food_positive} and {service_amazing}. {recommendation_strong}.",
                ],
                "bar": [
                    "Fantastic bar! {drink_excellent} drinks and {service_amazing}. {atmosphere_perfect}.",
                    "Perfect spot! {drink_quality} and {staff_amazing}. {occasion} was incredible.",
                ],
                "cafe": [
                    "Wonderful cafe! {coffee_excellent} coffee and {service_amazing}. {atmosphere_perfect}."
                ],
                "hotel": [
                    "Exceptional hotel! {room_amazing} and {staff_amazing}. {amenity_perfect} stay.",
                    "Perfect hotel experience! {room_excellent} with {service_perfect}. Highly recommend!",
                ],
                "retail": [
                    "Outstanding store! {service_amazing} and {product_excellent}. {shopping_experience}."
                ],
            },
        }

    def _initialize_fillers(self) -> Dict[str, List[str]]:
        """Initialize placeholder fillers for realistic content."""
        return {
            # Restaurant/food related
            "restaurant_name": [
                "Mario's Italian",
                "Golden Dragon",
                "Burger Palace",
                "Taco Fiesta",
                "Sushi Zen",
                "Mama's Kitchen",
            ],
            "meal_type": ["dinner", "lunch", "breakfast", "brunch"],
            "food_issue": [
                "food was cold",
                "portions were tiny",
                "taste was bland",
                "ingredients were old",
            ],
            "food_description": [
                "flavors were amazing",
                "presentation was beautiful",
                "ingredients were fresh",
            ],
            "food_positive": [
                "food was incredible",
                "dishes were outstanding",
                "cuisine was exceptional",
            ],
            "food_excellent": [
                "food was phenomenal",
                "dishes were spectacular",
                "cuisine was world-class",
            ],
            "food_mediocre": [
                "food was just okay",
                "dishes were average",
                "cuisine was nothing special",
            ],
            "food_mixed": [
                "some dishes were good, others not",
                "food was hit or miss",
                "inconsistent quality",
            ],
            "food_hit_miss": [
                "some items were great, others disappointing",
                "mixed bag of dishes",
            ],
            "cold_food": ["cold pizza", "lukewarm soup", "frozen dessert"],
            "decline_reason": [
                "quality has dropped significantly",
                "service has gotten worse",
                "prices have gone up",
            ],
            "specific_complaint": [
                "the manager was rude",
                "bathrooms were filthy",
                "music was too loud",
            ],
            # Service related
            "service_issue": [
                "service was terrible",
                "waiter was rude",
                "staff ignored us",
                "manager was unhelpful",
            ],
            "service_description": [
                "service was attentive",
                "staff was friendly",
                "waiter was knowledgeable",
            ],
            "service_fail": [
                "staff was incompetent",
                "service was nonexistent",
                "waiter disappeared",
            ],
            "service_okay": [
                "service was acceptable",
                "staff did their job",
                "waiter was adequate",
            ],
            "service_mixed": [
                "service was inconsistent",
                "some staff were good, others not",
            ],
            "service_good": [
                "service was excellent",
                "staff was attentive",
                "waiter was professional",
            ],
            "service_excellent": [
                "service was outstanding",
                "staff went above and beyond",
            ],
            "service_perfect": ["service was impeccable", "staff was perfect"],
            "service_amazing": ["service was phenomenal", "staff was incredible"],
            "service_complaint": ["front desk was unhelpful", "concierge was rude"],
            # Money/price related
            "money_waste": [
                "complete waste of money",
                "not worth a penny",
                "money down the drain",
            ],
            "price_complaint": [
                "overpriced for the quality",
                "not worth the money",
                "expensive for what you get",
            ],
            "price_concern": [
                "a bit pricey",
                "on the expensive side",
                "costs more than expected",
            ],
            "price_assessment": ["fairly priced", "reasonable prices", "good value"],
            "price_fair": [
                "prices are fair",
                "reasonable for the quality",
                "good value for money",
            ],
            "price_value": [
                "worth every penny",
                "excellent value",
                "prices match the quality",
            ],
            "price": ["$15", "$25", "$35", "$45"],
            # Time related
            "wait_time": ["45 minute", "30 minute", "hour long", "20 minute"],
            # Bar/drink related
            "bar_name": [
                "The Tipsy Teapot",
                "Brewsky's",
                "Liquid Lounge",
                "Cheers Bar",
            ],
            "drink": ["beer", "wine", "cocktail", "martini", "margarita"],
            "drink_quality": ["excellent", "terrible", "average", "outstanding"],
            "drink_okay": [
                "drink was acceptable",
                "beer was drinkable",
                "wine was okay",
            ],
            "drink_mixed": ["some drinks were good", "mixed quality cocktails"],
            "drink_excellent": ["drinks were perfect", "cocktails were outstanding"],
            "drink_complaint": [
                "drinks were watered down",
                "beer was flat",
                "wine was corked",
            ],
            # Atmosphere related
            "atmosphere_complaint": [
                "atmosphere was depressing",
                "place was dirty",
                "music was awful",
            ],
            "atmosphere_neutral": ["atmosphere was nothing special", "decor was bland"],
            "atmosphere_comment": [
                "atmosphere was cozy",
                "decor was nice",
                "music was pleasant",
            ],
            "atmosphere_positive": [
                "atmosphere was great",
                "place was charming",
                "music was perfect",
            ],
            "atmosphere_amazing": ["atmosphere was incredible", "place was magical"],
            "atmosphere_perfect": ["atmosphere was perfect", "ambiance was ideal"],
            # Hotel related
            "hotel_name": [
                "Grand Plaza",
                "Comfort Suites",
                "Luxury Inn",
                "Budget Lodge",
            ],
            "room_issue": [
                "room was filthy",
                "bed was uncomfortable",
                "bathroom was disgusting",
            ],
            "room_description": [
                "clean basic room",
                "comfortable standard room",
                "spacious suite",
            ],
            "room_positive": ["beautiful", "spacious", "well-appointed"],
            "room_amazing": ["luxurious", "stunning", "magnificent"],
            "room_excellent": ["excellent", "wonderful", "superb"],
            "staff_issue": [
                "staff was rude",
                "concierge was unhelpful",
                "housekeeping was poor",
            ],
            "staff_neutral": ["staff was professional", "service was adequate"],
            "staff_friendly": ["staff was welcoming", "concierge was helpful"],
            "staff_amazing": ["staff was exceptional", "service was outstanding"],
            "dirty_condition": ["Filthy", "Disgusting", "Unsanitary"],
            "amenity_fail": ["broken TV", "no hot water", "faulty AC"],
            "amenity_comment": ["basic amenities", "standard facilities"],
            "amenity_good": ["good amenities", "nice facilities"],
            "amenity_perfect": ["perfect amenities", "excellent facilities"],
            # Retail related
            "product_issue": [
                "products were low quality",
                "items were damaged",
                "selection was poor",
            ],
            "product_mixed": ["some products were good", "mixed quality items"],
            "product_good": ["good product selection", "quality merchandise"],
            "product_excellent": ["excellent products", "high-quality items"],
            "staff_attitude": [
                "staff was rude",
                "employees were unhelpful",
                "salesperson was pushy",
            ],
            "store_condition": [
                "store was messy",
                "shelves were empty",
                "place was disorganized",
            ],
            "shopping_experience": [
                "shopping experience was fantastic",
                "store made shopping enjoyable",
            ],
            # General
            "recommendation": [
                "Would recommend to friends",
                "Definitely coming back",
                "Worth the visit",
            ],
            "recommendation_strong": [
                "Absolutely recommend",
                "Must visit",
                "Don't miss this place",
            ],
            "recommendation_avoid": ["Stay away", "Don't bother", "Save your money"],
            "occasion": ["a night out", "happy hour", "date night", "celebration"],
            "coffee_quality": ["excellent", "terrible", "average", "outstanding"],
            "coffee_mediocre": ["coffee was just okay", "brew was average"],
            "coffee_excellent": ["coffee was perfect", "brew was outstanding"],
            "bad_taste": ["dirty water", "burnt coffee", "stale beans"],
            "quality_level": ["poor", "subpar", "mediocre"],
        }

    def _load_custom_templates(self, templates_file: str):
        """Load custom templates from JSON file."""
        try:
            with open(templates_file, "r", encoding="utf-8") as f:
                custom_templates = json.load(f)
            # Merge with default templates
            self._merge_templates(custom_templates)
            print(f"✅ Loaded custom templates from {templates_file}")
        except Exception as e:
            print(f"⚠️  Failed to load custom templates: {e}")

    def _merge_templates(self, custom_templates: Dict):
        """Merge custom templates with existing ones."""
        for stars, categories in custom_templates.items():
            if stars not in self.templates:
                self.templates[stars] = {}
            for category, templates in categories.items():
                if category not in self.templates[stars]:
                    self.templates[stars][category] = []
                self.templates[stars][category].extend(templates)

    def generate_review(
        self,
        stars: int,
        business_type: str = "restaurant",
        template: Optional[str] = None,
    ) -> str:
        """
        Generate a single synthetic review.

        Args:
            stars: Star rating (1-5)
            business_type: Type of business (restaurant, bar, cafe, hotel, retail)
            template: Specific template to use (optional)

        Returns:
            Generated review text
        """
        if stars not in range(1, 6):
            raise ValueError("Stars must be between 1 and 5")

        if business_type not in self.templates[stars]:
            business_type = "restaurant"  # Default fallback

        # Select template
        if template:
            review_template = template
        else:
            templates = self.templates[stars][business_type]
            review_template = random.choice(templates)

        # Fill placeholders
        review = self._fill_placeholders(review_template)

        return review

    def _fill_placeholders(self, template: str) -> str:
        """Fill placeholders in template with realistic content."""
        review = template

        # Find all placeholders in the template
        placeholders = re.findall(r"\{(\w+)\}", template)

        for placeholder in placeholders:
            if placeholder in self.fillers:
                filler = random.choice(self.fillers[placeholder])
                review = review.replace(f"{{{placeholder}}}", filler)
            else:
                # If no filler found, keep the placeholder
                print(f"⚠️  No filler found for placeholder: {placeholder}")

        return review

    def generate_batch(
        self,
        count: int,
        stars: Optional[int] = None,
        business_type: str = "restaurant",
        balanced: bool = True,
    ) -> List[Dict]:
        """
        Generate a batch of synthetic reviews.

        Args:
            count: Number of reviews to generate
            stars: Fixed star rating (if None, random 1-5)
            business_type: Business type for all reviews
            balanced: If True and stars=None, balance across star ratings

        Returns:
            List of review dictionaries with 'text', 'stars', 'business_type'
        """
        reviews = []

        if balanced and stars is None:
            # Generate balanced across star ratings
            stars_per_rating = count // 5
            extra = count % 5

            star_counts = {}
            for s in range(1, 6):
                star_counts[s] = stars_per_rating
            # Add extras to higher ratings
            for s in range(5, 5 - extra, -1):
                star_counts[s] += 1

            for star_rating, star_count in star_counts.items():
                for _ in range(star_count):
                    review_text = self.generate_review(star_rating, business_type)
                    reviews.append(
                        {
                            "text": review_text,
                            "stars": star_rating,
                            "business_type": business_type,
                        }
                    )
        else:
            # Generate with fixed or random stars
            for _ in range(count):
                star_rating = stars if stars else random.randint(1, 5)
                review_text = self.generate_review(star_rating, business_type)
                reviews.append(
                    {
                        "text": review_text,
                        "stars": star_rating,
                        "business_type": business_type,
                    }
                )

        # Shuffle to mix star ratings
        random.shuffle(reviews)
        return reviews

    def save_reviews(self, reviews: List[Dict], filepath: str):
        """Save generated reviews to JSONL file."""
        with open(filepath, "w", encoding="utf-8") as f:
            for review in reviews:
                json.dump(review, f, ensure_ascii=False)
                f.write("\n")
        print(f"💾 Saved {len(reviews)} reviews to {filepath}")


if __name__ == "__main__":
    # Example usage
    generator = YelpTemplateGenerator()

    # Generate single review
    review = generator.generate_review(stars=5, business_type="restaurant")
    print("Sample 5-star review:")
    print(review)
    print()

    # Generate batch
    reviews = generator.generate_batch(count=10, balanced=True)
    print("Generated 10 balanced reviews:")
    for i, review in enumerate(reviews[:3], 1):
        print(f"{i}. {review['stars']}⭐: {review['text'][:80]}...")

    # Save to file
    generator.save_reviews(reviews, "data/synthetic/yelp_template_reviews.jsonl")
