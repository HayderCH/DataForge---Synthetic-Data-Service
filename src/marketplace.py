#!/usr/bin/env python3
"""
DataForge Marketplace

A marketplace for trading synthetic datasets, models, and generation templates.

Features:
- Dataset marketplace with upload/download
- Model marketplace for sharing trained models
- Template marketplace for prompt templates
- User ratings and reviews
- Basic trading simulation
"""

import json
import logging
from typing import Dict, List, Optional, Any
from pathlib import Path
import uuid
from datetime import datetime
from dataclasses import dataclass, asdict
import streamlit as st
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class MarketplaceItem:
    """Base class for marketplace items."""

    id: str
    name: str
    description: str
    creator: str
    price: float
    category: str
    tags: List[str]
    created_at: datetime
    downloads: int = 0
    rating: float = 0.0
    reviews: Optional[List[Dict[str, Any]]] = None
    metadata: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        if self.reviews is None:
            self.reviews = []
        if self.metadata is None:
            self.metadata = {}


@dataclass
class DatasetItem:
    """Synthetic dataset for sale."""

    marketplace_item: MarketplaceItem
    data_format: str
    num_samples: int
    data_types: List[str]
    quality_metrics: Dict[str, float]

    @property
    def id(self):
        return self.marketplace_item.id

    @property
    def name(self):
        return self.marketplace_item.name

    @property
    def description(self):
        return self.marketplace_item.description

    @property
    def creator(self):
        return self.marketplace_item.creator

    @property
    def price(self):
        return self.marketplace_item.price

    @property
    def category(self):
        return self.marketplace_item.category

    @property
    def tags(self):
        return self.marketplace_item.tags

    @property
    def created_at(self):
        return self.marketplace_item.created_at

    @property
    def downloads(self):
        return self.marketplace_item.downloads

    @property
    def rating(self):
        return self.marketplace_item.rating

    @property
    def reviews(self):
        return self.marketplace_item.reviews

    @property
    def metadata(self):
        return self.marketplace_item.metadata


@dataclass
class ModelItem:
    """Trained model for sale."""

    marketplace_item: MarketplaceItem
    model_type: str
    framework: str
    performance_metrics: Dict[str, float]
    model_size: str

    @property
    def id(self):
        return self.marketplace_item.id

    @property
    def name(self):
        return self.marketplace_item.name

    @property
    def description(self):
        return self.marketplace_item.description

    @property
    def creator(self):
        return self.marketplace_item.creator

    @property
    def price(self):
        return self.marketplace_item.price

    @property
    def category(self):
        return self.marketplace_item.category

    @property
    def tags(self):
        return self.marketplace_item.tags

    @property
    def created_at(self):
        return self.marketplace_item.created_at

    @property
    def downloads(self):
        return self.marketplace_item.downloads

    @property
    def rating(self):
        return self.marketplace_item.rating

    @property
    def reviews(self):
        return self.marketplace_item.reviews

    @property
    def metadata(self):
        return self.marketplace_item.metadata


@dataclass
class TemplateItem:
    """Prompt template for sale."""

    marketplace_item: MarketplaceItem
    template_type: str
    variables: List[str]
    example_output: str
    compatibility: List[str]

    @property
    def id(self):
        return self.marketplace_item.id

    @property
    def name(self):
        return self.marketplace_item.name

    @property
    def description(self):
        return self.marketplace_item.description

    @property
    def creator(self):
        return self.marketplace_item.creator

    @property
    def price(self):
        return self.marketplace_item.price

    @property
    def category(self):
        return self.marketplace_item.category

    @property
    def tags(self):
        return self.marketplace_item.tags

    @property
    def created_at(self):
        return self.marketplace_item.created_at

    @property
    def downloads(self):
        return self.marketplace_item.downloads

    @property
    def rating(self):
        return self.marketplace_item.rating

    @property
    def reviews(self):
        return self.marketplace_item.reviews

    @property
    def metadata(self):
        return self.marketplace_item.metadata


@dataclass
class User:
    """Marketplace user."""

    id: str
    username: str
    email: str
    balance: float = 100.0  # Starting balance
    purchased_items: List[str] = None
    created_items: List[str] = None

    def __post_init__(self):
        if self.purchased_items is None:
            self.purchased_items = []
        if self.created_items is None:
            self.created_items = []


class DataForgeMarketplace:
    """
    Main marketplace class handling all trading operations.
    """

    def __init__(self, data_dir: str = "marketplace_data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)

        # Data storage
        self.datasets: Dict[str, DatasetItem] = {}
        self.models: Dict[str, ModelItem] = {}
        self.templates: Dict[str, TemplateItem] = {}
        self.users: Dict[str, User] = {}

        # Load existing data
        self._load_data()

        logger.info("DataForge Marketplace initialized")

    def _load_data(self):
        """Load marketplace data from disk."""
        try:
            # Load datasets
            datasets_file = self.data_dir / "datasets.json"
            if datasets_file.exists():
                with open(datasets_file, "r") as f:
                    datasets_data = json.load(f)
                    for item_data in datasets_data:
                        created_at = datetime.fromisoformat(item_data["created_at"])
                        marketplace_item = MarketplaceItem(
                            id=item_data["id"],
                            name=item_data["name"],
                            description=item_data["description"],
                            creator=item_data["creator"],
                            price=item_data["price"],
                            category=item_data["category"],
                            tags=item_data["tags"],
                            created_at=created_at,
                            downloads=item_data.get("downloads", 0),
                            rating=item_data.get("rating", 0.0),
                            reviews=item_data.get("reviews", []),
                            metadata=item_data.get("metadata", {}),
                        )
                        dataset_item = DatasetItem(
                            marketplace_item=marketplace_item,
                            data_format=item_data["data_format"],
                            num_samples=item_data["num_samples"],
                            data_types=item_data["data_types"],
                            quality_metrics=item_data["quality_metrics"],
                        )
                        self.datasets[item_data["id"]] = dataset_item

            # Load models
            models_file = self.data_dir / "models.json"
            if models_file.exists():
                with open(models_file, "r") as f:
                    models_data = json.load(f)
                    for item_data in models_data:
                        item_data["created_at"] = datetime.fromisoformat(
                            item_data["created_at"]
                        )
                        self.models[item_data["id"]] = ModelItem(**item_data)

            # Load templates
            templates_file = self.data_dir / "templates.json"
            if templates_file.exists():
                with open(templates_file, "r") as f:
                    templates_data = json.load(f)
                    for item_data in templates_data:
                        item_data["created_at"] = datetime.fromisoformat(
                            item_data["created_at"]
                        )
                        self.templates[item_data["id"]] = TemplateItem(**item_data)

            # Load users
            users_file = self.data_dir / "users.json"
            if users_file.exists():
                with open(users_file, "r") as f:
                    users_data = json.load(f)
                    for user_data in users_data:
                        self.users[user_data["id"]] = User(**user_data)

        except Exception as e:
            logger.error(f"Error loading marketplace data: {e}")

    def _save_data(self):
        """Save marketplace data to disk."""
        try:
            # Save datasets
            datasets_data = [asdict(item) for item in self.datasets.values()]
            for item in datasets_data:
                item["created_at"] = item["created_at"].isoformat()
            with open(self.data_dir / "datasets.json", "w") as f:
                json.dump(datasets_data, f, indent=2)

            # Save models
            models_data = [asdict(item) for item in self.models.values()]
            for item in models_data:
                item["created_at"] = item["created_at"].isoformat()
            with open(self.data_dir / "models.json", "w") as f:
                json.dump(models_data, f, indent=2)

            # Save templates
            templates_data = [asdict(item) for item in self.templates.values()]
            for item in templates_data:
                item["created_at"] = item["created_at"].isoformat()
            with open(self.data_dir / "templates.json", "w") as f:
                json.dump(templates_data, f, indent=2)

            # Save users
            users_data = [asdict(user) for user in self.users.values()]
            with open(self.data_dir / "users.json", "w") as f:
                json.dump(users_data, f, indent=2)

        except Exception as e:
            logger.error(f"Error saving marketplace data: {e}")

    def create_user(self, username: str, email: str) -> User:
        """Create a new user."""
        user_id = str(uuid.uuid4())
        user = User(id=user_id, username=username, email=email)
        self.users[user_id] = user
        self._save_data()
        logger.info(f"Created user: {username}")
        return user

    def get_or_create_user(self, username: str, email: str) -> User:
        """Get existing user or create new one."""
        for user in self.users.values():
            if user.username == username:
                return user
        return self.create_user(username, email)

    def add_dataset(
        self,
        creator: str,
        name: str,
        description: str,
        price: float,
        data_format: str,
        num_samples: int,
        data_types: List[str],
        quality_metrics: Dict[str, float],
        tags: List[str] = None,
    ) -> DatasetItem:
        """Add a dataset to the marketplace."""
        if tags is None:
            tags = []

        item_id = str(uuid.uuid4())
        marketplace_item = MarketplaceItem(
            id=item_id,
            name=name,
            description=description,
            creator=creator,
            price=price,
            category="dataset",
            tags=tags,
            created_at=datetime.now(),
        )

        dataset = DatasetItem(
            marketplace_item=marketplace_item,
            data_format=data_format,
            num_samples=num_samples,
            data_types=data_types,
            quality_metrics=quality_metrics,
        )

        self.datasets[item_id] = dataset

        # Add to creator's items
        if creator in self.users:
            self.users[creator].created_items.append(dataset.id)

        self._save_data()
        logger.info(f"Added dataset: {name}")
        return dataset

    def add_model(
        self,
        creator: str,
        name: str,
        description: str,
        price: float,
        model_type: str,
        framework: str,
        performance_metrics: Dict[str, float],
        model_size: str,
        tags: List[str] = None,
    ) -> ModelItem:
        """Add a model to the marketplace."""
        if tags is None:
            tags = []

        model = ModelItem(
            id=str(uuid.uuid4()),
            name=name,
            description=description,
            creator=creator,
            price=price,
            category="model",
            tags=tags,
            created_at=datetime.now(),
            model_type=model_type,
            framework=framework,
            performance_metrics=performance_metrics,
            model_size=model_size,
        )

        self.models[model.id] = model

        # Add to creator's items
        if creator in self.users:
            self.users[creator].created_items.append(model.id)

        self._save_data()
        logger.info(f"Added model: {name}")
        return model

    def add_template(
        self,
        creator: str,
        name: str,
        description: str,
        price: float,
        template_type: str,
        variables: List[str],
        example_output: str,
        compatibility: List[str],
        tags: List[str] = None,
    ) -> TemplateItem:
        """Add a template to the marketplace."""
        if tags is None:
            tags = []

        template = TemplateItem(
            id=str(uuid.uuid4()),
            name=name,
            description=description,
            creator=creator,
            price=price,
            category="template",
            tags=tags,
            created_at=datetime.now(),
            template_type=template_type,
            variables=variables,
            example_output=example_output,
            compatibility=compatibility,
        )

        self.templates[template.id] = template

        # Add to creator's items
        if creator in self.users:
            self.users[creator].created_items.append(template.id)

        self._save_data()
        logger.info(f"Added template: {name}")
        return template

    def purchase_item(self, user_id: str, item_id: str) -> bool:
        """Purchase an item."""
        if user_id not in self.users:
            logger.error(f"User {user_id} not found")
            return False

        user = self.users[user_id]
        item = None
        item_type = ""

        # Find the item
        if item_id in self.datasets:
            item = self.datasets[item_id]
            item_type = "dataset"
        elif item_id in self.models:
            item = self.models[item_id]
            item_type = "model"
        elif item_id in self.templates:
            item = self.templates[item_id]
            item_type = "template"

        if not item:
            logger.error(f"Item {item_id} not found")
            return False

        # Check balance
        if user.balance < item.price:
            logger.error(f"Insufficient balance: {user.balance} < {item.price}")
            return False

        # Process purchase
        user.balance -= item.price
        user.purchased_items.append(item_id)
        item.downloads += 1

        # Give some earnings to creator (simplified)
        if item.creator in self.users:
            creator = self.users[item.creator]
            creator.balance += item.price * 0.8  # 80% to creator

        self._save_data()
        logger.info(f"User {user_id} purchased {item_type}: {item.name}")
        return True

    def add_review(self, item_id: str, user_id: str, rating: float, comment: str):
        """Add a review to an item."""
        item = None

        # Find the item
        if item_id in self.datasets:
            item = self.datasets[item_id]
        elif item_id in self.models:
            item = self.models[item_id]
        elif item_id in self.templates:
            item = self.templates[item_id]

        if not item:
            logger.error(f"Item {item_id} not found")
            return

        # Add review
        review = {
            "user_id": user_id,
            "rating": rating,
            "comment": comment,
            "timestamp": datetime.now().isoformat(),
        }

        item.reviews.append(review)

        # Update average rating
        ratings = [r["rating"] for r in item.reviews]
        item.rating = sum(ratings) / len(ratings)

        self._save_data()
        logger.info(f"Added review to item {item_id}")

    def get_popular_items(
        self, category: str = None, limit: int = 10
    ) -> List[MarketplaceItem]:
        """Get popular items by downloads and rating."""
        all_items = []

        if category in [None, "dataset"]:
            all_items.extend(self.datasets.values())
        if category in [None, "model"]:
            all_items.extend(self.models.values())
        if category in [None, "template"]:
            all_items.extend(self.templates.values())

        # Sort by popularity score (downloads * rating)
        sorted_items = sorted(
            all_items, key=lambda x: (x.downloads * x.rating), reverse=True
        )

        return sorted_items[:limit]

    def search_items(self, query: str, category: str = None) -> List[MarketplaceItem]:
        """Search items by name, description, or tags."""
        query = query.lower()
        results = []

        def matches(item):
            return (
                query in item.name.lower()
                or query in item.description.lower()
                or any(query in tag.lower() for tag in item.tags)
            )

        if category in [None, "dataset"]:
            results.extend([item for item in self.datasets.values() if matches(item)])
        if category in [None, "model"]:
            results.extend([item for item in self.models.values() if matches(item)])
        if category in [None, "template"]:
            results.extend([item for item in self.templates.values() if matches(item)])

        return results


def create_sample_marketplace_data(marketplace: DataForgeMarketplace):
    """Create sample data for demonstration."""
    # Create sample users
    user1 = marketplace.create_user("alice_synth", "alice@example.com")
    user2 = marketplace.create_user("bob_ml", "bob@example.com")
    user3 = marketplace.create_user("charlie_data", "charlie@example.com")

    # Add sample datasets
    marketplace.add_dataset(
        creator=user1.id,
        name="High-Quality Yelp Reviews Dataset",
        description="1,000 synthetic 5-star restaurant reviews with 97% sentiment accuracy",
        price=25.0,
        data_format="json",
        num_samples=1000,
        data_types=["yelp_reviews"],
        quality_metrics={"sentiment_accuracy": 0.97, "diversity_score": 0.85},
        tags=["yelp", "restaurants", "high-quality", "sentiment"],
    )

    marketplace.add_dataset(
        creator=user2.id,
        name="Mixed Business Reviews",
        description="500 diverse reviews across different business types",
        price=15.0,
        data_format="csv",
        num_samples=500,
        data_types=["yelp_reviews"],
        quality_metrics={"sentiment_accuracy": 0.89, "diversity_score": 0.92},
        tags=["mixed", "diverse", "business"],
    )

    # Add sample models
    marketplace.add_model(
        creator=user2.id,
        name="Phi-2 Fine-tuned Review Generator",
        description="Fine-tuned Phi-2 model for generating realistic Yelp reviews",
        price=50.0,
        model_type="llm",
        framework="transformers",
        performance_metrics={"sentiment_accuracy": 0.97, "perplexity": 12.3},
        model_size="2.7B parameters",
        tags=["phi-2", "fine-tuned", "reviews", "llm"],
    )

    # Add sample templates
    marketplace.add_template(
        creator=user3.id,
        name="Restaurant Review Template Pack",
        description="50+ prompt templates for generating restaurant reviews",
        price=10.0,
        template_type="review_generation",
        variables=["stars", "restaurant_type", "cuisine"],
        example_output="This amazing Italian restaurant exceeded my expectations...",
        compatibility=["phi-2", "gpt-2", "llama"],
        tags=["restaurant", "templates", "prompts"],
    )

    # Add some reviews
    datasets = list(marketplace.datasets.values())
    if datasets:
        marketplace.add_review(
            datasets[0].id, user2.id, 4.5, "Great quality data, very realistic!"
        )
        marketplace.add_review(
            datasets[0].id, user3.id, 5.0, "Perfect for my ML project"
        )

    logger.info("Created sample marketplace data")


# Streamlit UI components
def render_marketplace_page(marketplace: DataForgeMarketplace):
    """Render the marketplace page in Streamlit."""
    st.title("🛒 DataForge Marketplace")
    st.markdown("Trade synthetic datasets, models, and templates")

    # User management
    if "user" not in st.session_state:
        st.session_state.user = None

    # Login/Create account
    if st.session_state.user is None:
        st.subheader("Welcome to the Marketplace!")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Login")
            username = st.text_input("Username", key="login_username")
            email = st.text_input("Email", key="login_email")

            if st.button("Login / Create Account"):
                if username and email:
                    user = marketplace.get_or_create_user(username, email)
                    st.session_state.user = user
                    st.success(f"Welcome, {username}!")
                    st.rerun()
                else:
                    st.error("Please enter username and email")

        with col2:
            st.markdown("### Marketplace Stats")
            st.metric("Total Datasets", len(marketplace.datasets))
            st.metric("Total Models", len(marketplace.models))
            st.metric("Total Templates", len(marketplace.templates))
            st.metric("Active Users", len(marketplace.users))

        return

    user = st.session_state.user

    # User info
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Balance", f"${user.balance:.2f}")
    with col2:
        st.metric("Items Purchased", len(user.purchased_items))
    with col3:
        st.metric("Items Created", len(user.created_items))

    # Navigation
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["🏠 Browse", "📊 Datasets", "🤖 Models", "📝 Templates", "➕ Sell"]
    )

    with tab1:
        st.subheader("Popular Items")
        popular_items = marketplace.get_popular_items(limit=6)

        if popular_items:
            cols = st.columns(3)
            for i, item in enumerate(popular_items):
                with cols[i % 3]:
                    with st.container():
                        st.markdown(f"**{item.name}**")
                        st.caption(f"by {item.creator}")
                        st.write(item.description[:100] + "...")
                        st.metric("Rating", f"{item.rating:.1f} ⭐")
                        st.metric("Downloads", item.downloads)

                        if item.id not in user.purchased_items:
                            if st.button(
                                f"Buy ${item.price:.2f}", key=f"buy_{item.id}"
                            ):
                                if marketplace.purchase_item(user.id, item.id):
                                    st.success("Purchase successful!")
                                    user.balance -= item.price
                                    user.purchased_items.append(item.id)
                                    st.rerun()
                                else:
                                    st.error("Purchase failed")
                        else:
                            st.success("✅ Owned")
        else:
            st.info("No items available yet. Check back soon!")

    with tab2:
        st.subheader("📊 Synthetic Datasets")

        # Search
        search_query = st.text_input("Search datasets", key="dataset_search")

        if search_query:
            datasets = marketplace.search_items(search_query, "dataset")
        else:
            datasets = list(marketplace.datasets.values())

        if datasets:
            for dataset in datasets:
                with st.expander(f"{dataset.name} - ${dataset.price:.2f}"):
                    st.write(f"**Creator:** {dataset.creator}")
                    st.write(f"**Description:** {dataset.description}")
                    st.write(f"**Samples:** {dataset.num_samples}")
                    st.write(f"**Format:** {dataset.data_format}")
                    st.write(f"**Quality:** {dataset.quality_metrics}")
                    st.metric("Rating", f"{dataset.rating:.1f} ⭐")
                    st.metric("Downloads", dataset.downloads)

                    if dataset.id not in user.purchased_items:
                        if st.button(
                            f"Buy Dataset - ${dataset.price:.2f}",
                            key=f"buy_dataset_{dataset.id}",
                        ):
                            if marketplace.purchase_item(user.id, dataset.id):
                                st.success("Dataset purchased!")
                                st.rerun()
                            else:
                                st.error("Purchase failed")
                    else:
                        st.success("✅ Owned")

                    # Reviews
                    if dataset.reviews:
                        st.subheader("Reviews")
                        for review in dataset.reviews[-3:]:  # Show last 3
                            st.write(f"⭐ {review['rating']}: {review['comment']}")
        else:
            st.info("No datasets available")

    with tab3:
        st.subheader("🤖 AI Models")

        search_query = st.text_input("Search models", key="model_search")

        if search_query:
            models = marketplace.search_items(search_query, "model")
        else:
            models = list(marketplace.models.values())

        if models:
            for model in models:
                with st.expander(f"{model.name} - ${model.price:.2f}"):
                    st.write(f"**Creator:** {model.creator}")
                    st.write(f"**Description:** {model.description}")
                    st.write(f"**Type:** {model.model_type}")
                    st.write(f"**Framework:** {model.framework}")
                    st.write(f"**Size:** {model.model_size}")
                    st.write(f"**Performance:** {model.performance_metrics}")
                    st.metric("Rating", f"{model.rating:.1f} ⭐")

                    if model.id not in user.purchased_items:
                        if st.button(
                            f"Buy Model - ${model.price:.2f}",
                            key=f"buy_model_{model.id}",
                        ):
                            if marketplace.purchase_item(user.id, model.id):
                                st.success("Model purchased!")
                                st.rerun()
                            else:
                                st.error("Purchase failed")
                    else:
                        st.success("✅ Owned")
        else:
            st.info("No models available")

    with tab4:
        st.subheader("📝 Prompt Templates")

        search_query = st.text_input("Search templates", key="template_search")

        if search_query:
            templates = marketplace.search_items(search_query, "template")
        else:
            templates = list(marketplace.templates.values())

        if templates:
            for template in templates:
                with st.expander(f"{template.name} - ${template.price:.2f}"):
                    st.write(f"**Creator:** {template.creator}")
                    st.write(f"**Description:** {template.description}")
                    st.write(f"**Type:** {template.template_type}")
                    st.write(f"**Variables:** {', '.join(template.variables)}")
                    st.write(
                        f"**Compatible with:** {', '.join(template.compatibility)}"
                    )
                    st.write("**Example Output:**")
                    st.code(template.example_output[:200] + "...")

                    if template.id not in user.purchased_items:
                        if st.button(
                            f"Buy Template - ${template.price:.2f}",
                            key=f"buy_template_{template.id}",
                        ):
                            if marketplace.purchase_item(user.id, template.id):
                                st.success("Template purchased!")
                                st.rerun()
                            else:
                                st.error("Purchase failed")
                    else:
                        st.success("✅ Owned")
        else:
            st.info("No templates available")

    with tab5:
        st.subheader("➕ Sell Your Creations")

        item_type = st.selectbox(
            "What would you like to sell?", ["Dataset", "Model", "Template"]
        )

        with st.form(f"sell_{item_type.lower()}_form"):
            name = st.text_input("Name")
            description = st.text_area("Description")
            price = st.number_input("Price ($)", min_value=0.0, step=0.5)
            tags = st.text_input("Tags (comma-separated)")

            if item_type == "Dataset":
                data_format = st.selectbox("Format", ["json", "csv", "parquet"])
                num_samples = st.number_input("Number of Samples", min_value=1)
                data_types = st.text_input("Data Types (comma-separated)")
                quality_sentiment = st.slider("Sentiment Accuracy", 0.0, 1.0, 0.8)
                quality_diversity = st.slider("Diversity Score", 0.0, 1.0, 0.7)

            elif item_type == "Model":
                model_type = st.selectbox(
                    "Model Type", ["llm", "classifier", "regressor"]
                )
                framework = st.selectbox(
                    "Framework", ["transformers", "sklearn", "pytorch"]
                )
                model_size = st.text_input("Model Size")
                perf_accuracy = st.slider("Accuracy", 0.0, 1.0, 0.9)
                perf_perplexity = st.slider("Perplexity (for LLMs)", 1.0, 50.0, 15.0)

            elif item_type == "Template":
                template_type = st.selectbox(
                    "Template Type",
                    ["review_generation", "text_augmentation", "classification"],
                )
                variables = st.text_input("Variables (comma-separated)")
                example_output = st.text_area("Example Output")
                compatibility = st.text_input("Compatible Models (comma-separated)")

            submitted = st.form_submit_button("List Item")

            if submitted:
                try:
                    tags_list = [tag.strip() for tag in tags.split(",") if tag.strip()]

                    if item_type == "Dataset":
                        data_types_list = [
                            dt.strip() for dt in data_types.split(",") if dt.strip()
                        ]
                        marketplace.add_dataset(
                            creator=user.id,
                            name=name,
                            description=description,
                            price=price,
                            data_format=data_format,
                            num_samples=num_samples,
                            data_types=data_types_list,
                            quality_metrics={
                                "sentiment_accuracy": quality_sentiment,
                                "diversity_score": quality_diversity,
                            },
                            tags=tags_list,
                        )

                    elif item_type == "Model":
                        marketplace.add_model(
                            creator=user.id,
                            name=name,
                            description=description,
                            price=price,
                            model_type=model_type,
                            framework=framework,
                            performance_metrics={
                                "accuracy": perf_accuracy,
                                "perplexity": perf_perplexity,
                            },
                            model_size=model_size,
                            tags=tags_list,
                        )

                    elif item_type == "Template":
                        variables_list = [
                            v.strip() for v in variables.split(",") if v.strip()
                        ]
                        compatibility_list = [
                            c.strip() for c in compatibility.split(",") if c.strip()
                        ]
                        marketplace.add_template(
                            creator=user.id,
                            name=name,
                            description=description,
                            price=price,
                            template_type=template_type,
                            variables=variables_list,
                            example_output=example_output,
                            compatibility=compatibility_list,
                            tags=tags_list,
                        )

                    st.success(f"{item_type} listed successfully!")
                    st.rerun()

                except Exception as e:
                    st.error(f"Error listing item: {e}")


if __name__ == "__main__":
    # Create marketplace and add sample data
    marketplace = DataForgeMarketplace()
    if (
        not marketplace.datasets
        and not marketplace.models
        and not marketplace.templates
    ):
        create_sample_marketplace_data(marketplace)

    # For testing without Streamlit
    print("DataForge Marketplace Demo")
    print(f"Datasets: {len(marketplace.datasets)}")
    print(f"Models: {len(marketplace.models)}")
    print(f"Templates: {len(marketplace.templates)}")
    print(f"Users: {len(marketplace.users)}")
