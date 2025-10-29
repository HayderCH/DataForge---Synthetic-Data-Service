import streamlit as st
import json
import os
import requests
from marketplace import DataForgeMarketplace, render_marketplace_page

st.title("DataForge Synthetic Data Viewer")

# API base URL
API_BASE = "http://localhost:8000"

# Sidebar for generation
st.sidebar.header("Generate New Samples")

# Text generation from custom input
st.sidebar.subheader("Text Generation")
custom_text = st.sidebar.text_area(
    "Enter text to augment", "The quick brown fox jumps over the lazy dog."
)
if st.sidebar.button("Generate Text from Custom Input"):
    if custom_text.strip():
        st.sidebar.info("Calling API for text generation...")
        try:
            response = requests.post(
                f"{API_BASE}/generate/text",
                json={
                    "texts": [custom_text],
                    "output_file": "data/generated.jsonl",
                    "num_augs": 1,
                },
            )
            st.sidebar.write(f"Response: {response.text}")
            if response.status_code == 200:
                st.sidebar.success("Text generation completed!")
                st.rerun()
            else:
                st.sidebar.error(f"API Error: {response.text}")
        except Exception as e:
            st.sidebar.error(f"Connection Error: {e}")
    else:
        st.sidebar.error("Please enter some text.")

if st.sidebar.button("Generate Text from CSV"):
    st.sidebar.info("Calling API for text generation from CSV...")
    try:
        response = requests.post(
            f"{API_BASE}/generate/text",
            json={
                "input_file": "data/input.csv",
                "output_file": "data/generated.jsonl",
                "num_augs": 1,
            },
        )
        st.sidebar.write(f"Response: {response.text}")
        if response.status_code == 200:
            st.sidebar.success("Text generation from CSV completed!")
            st.rerun()
        else:
            st.sidebar.error(f"API Error: {response.text}")
    except Exception as e:
        st.sidebar.error(f"Connection Error: {e}")

# Image generation
st.sidebar.subheader("Image Generation")
image_prompt = st.sidebar.text_input("Enter image prompt", "a beautiful landscape")
if st.sidebar.button("Generate Image"):
    if image_prompt.strip():
        st.sidebar.info("Calling API for image generation...")
        try:
            response = requests.post(
                f"{API_BASE}/generate/image",
                json={
                    "prompts": [image_prompt],
                    "output_file": "data/generated_images.jsonl",
                },
            )
            st.sidebar.write(f"Response: {response.text}")
            if response.status_code == 200:
                st.sidebar.success("Image generation completed!")
                st.rerun()
            else:
                st.sidebar.error(f"API Error: {response.text}")
        except Exception as e:
            st.sidebar.error(f"Connection Error: {e}")
    else:
        st.sidebar.error("Please enter a prompt.")

# Hybrid generation
st.sidebar.subheader("Hybrid Generation")
hybrid_text = st.sidebar.text_area(
    "Enter text for hybrid generation", "A serene mountain landscape with a lake."
)
if st.sidebar.button("Generate Hybrid"):
    if hybrid_text.strip():
        st.sidebar.info("Calling API for hybrid generation...")
        try:
            response = requests.post(
                f"{API_BASE}/generate/hybrid",
                json={
                    "texts": [hybrid_text],
                    "output_file": "data/generated_hybrid.jsonl",
                    "num_augs": 1,
                },
            )
            st.sidebar.write(f"Response: {response.text}")
            if response.status_code == 200:
                st.sidebar.success("Hybrid generation completed!")
                st.rerun()
            else:
                st.sidebar.error(f"API Error: {response.text}")
        except Exception as e:
            st.sidebar.error(f"Connection Error: {e}")
    else:
        st.sidebar.error("Please enter some text.")

# Yelp Review Generation
st.sidebar.subheader("Yelp Review Generation")
yelp_generator_type = st.sidebar.selectbox(
    "Generator Type",
    ["template", "llm", "hybrid", "rag"],
    help="Choose the generation method: template (fast, reliable), llm (creative, Phi-2), hybrid (balanced), rag (contextual)",
)

# Star rating counts
st.sidebar.write("**Reviews per star rating:**")
col1, col2 = st.sidebar.columns(2)
with col1:
    stars_1_3 = []
    for star in [1, 2, 3]:
        count = st.sidebar.number_input(
            f"{star}⭐ reviews",
            min_value=0,
            max_value=100,
            value=10,
            key=f"star_{star}",
        )
        stars_1_3.append(count)

with col2:
    stars_4_5 = []
    for star in [4, 5]:
        count = st.sidebar.number_input(
            f"{star}⭐ reviews",
            min_value=0,
            max_value=100,
            value=10,
            key=f"star_{star}",
        )
        stars_4_5.append(count)

yelp_counts = stars_1_3 + stars_4_5
yelp_stars = [1, 2, 3, 4, 5]

# Model selection for LLM
if yelp_generator_type == "llm":
    yelp_model = st.sidebar.selectbox(
        "LLM Model",
        ["phi-2", "distilgpt2"],
        help="Phi-2 (recommended): 97% sentiment accuracy, DistilGPT-2: 46% sentiment accuracy",
    )
else:
    yelp_model = "phi-2"

# Batch size
yelp_batch_size = st.sidebar.slider(
    "Batch Size",
    min_value=5,
    max_value=50,
    value=20,
    help="Number of reviews to generate per batch (smaller = more stable memory usage)",
)

if st.sidebar.button("Generate Yelp Reviews"):
    total_reviews = sum(yelp_counts)
    if total_reviews == 0:
        st.sidebar.error("Please specify at least one review to generate.")
    else:
        st.sidebar.info(
            f"🚀 Generating {total_reviews} Yelp reviews with {yelp_generator_type}..."
        )

        # Progress bar
        progress_bar = st.sidebar.progress(0)
        status_text = st.sidebar.empty()

        try:
            payload = {
                "generator_type": yelp_generator_type,
                "stars": yelp_stars,
                "counts": yelp_counts,
                "model_name": yelp_model,
                "batch_size": yelp_batch_size,
                "output_file": "data/generated_yelp_reviews.jsonl",
            }

            response = requests.post(f"{API_BASE}/generate/yelp", json=payload)

            if response.status_code == 200:
                result = response.json()
                st.sidebar.success("✅ Yelp review generation completed!")

                # Display results
                st.sidebar.write("**Generation Results:**")
                st.sidebar.write(f"- Generator: {result['generator_type']}")
                st.sidebar.write(f"- Total Reviews: {result['total_reviews']}")
                st.sidebar.write(f"- Total Time: {result['total_time_seconds']:.2f}s")
                st.sidebar.write(
                    f"- Avg Time/Review: {result['avg_time_per_review']:.3f}s"
                )
                st.sidebar.write(f"- Peak Memory: {result['peak_memory_gb']:.2f}GB")
                st.sidebar.write(f"- Success Rate: {result['success_rate']:.1%}")

                # Update progress to 100%
                progress_bar.progress(1.0)
                status_text.text("✅ Generation completed!")

                st.rerun()
            else:
                st.sidebar.error(f"API Error: {response.text}")
                progress_bar.progress(0)
                status_text.text("❌ Generation failed")

        except Exception as e:
            st.sidebar.error(f"Connection Error: {e}")
            progress_bar.progress(0)
            status_text.text("❌ Connection failed")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Text Augmentations",
        "Generated Images",
        "Hybrid Pairs",
        "Yelp Reviews",
        "🛒 Marketplace",
    ]
)

with tab1:
    st.write("Viewing generated text augmentations from data/generated.jsonl")

    try:
        with open("../data/generated.jsonl", "r", encoding="utf-8") as f:
            samples = [json.loads(line) for line in f]

        st.write(f"Total samples: {len(samples)}")

        for i, sample in enumerate(samples):
            with st.expander(f"Sample {i+1}: " f"{sample['original_text'][:30]}..."):
                st.write(f"**Original Text:** {sample['original_text']}")
                st.write(f"**Augmented Text:** {sample['augmented_text']}")
                st.write(f"**Label:** {sample['synthetic_labels']}")
                st.write("**Provenance:**")
                st.json(sample["provenance"])
                st.write("**Metrics:**")
                st.json(sample["metrics"])

    except FileNotFoundError:
        st.error("Generated text data not found.")
        st.error("Run the text generation script first.")
    except json.JSONDecodeError as e:
        st.error(f"Error parsing JSON data: {e}")

with tab2:
    st.write("Viewing generated images from data/generated_images.jsonl")

    try:
        with open("../data/generated_images.jsonl", "r", encoding="utf-8") as f:
            images = [json.loads(line) for line in f]

        st.write(f"Total images: {len(images)}")

        for i, img_data in enumerate(images):
            with st.expander(f"Image {i+1}: {img_data['prompt'][:50]}..."):
                st.write(f"**Prompt:** {img_data['prompt']}")
                st.write("**Provenance:**")
                st.json(img_data["provenance"])
                st.write("**Metrics:**")
                st.json(img_data["metrics"])
                image_path = img_data["image_path"]
                if os.path.exists(image_path):
                    st.image(image_path, caption=f"Generated Image {i+1}")
                else:
                    st.error(f"Image file not found: {image_path}")

    except FileNotFoundError:
        st.error("Generated image data not found.")
        st.error("Run the image generation script first.")
    except json.JSONDecodeError as e:
        st.error(f"Error parsing JSON data: {e}")

with tab3:
    st.write("Viewing generated hybrid pairs from data/generated_hybrid.jsonl")

    try:
        with open("../data/generated_hybrid.jsonl", "r", encoding="utf-8") as f:
            hybrid_pairs = [json.loads(line) for line in f]

        st.write(f"Total hybrid pairs: {len(hybrid_pairs)}")

        for i, hybrid in enumerate(hybrid_pairs):
            with st.expander(
                f"Hybrid Pair {i+1}: " f"{hybrid['augmented_text'][:30]}..."
            ):
                st.write(f"**Original Text:** {hybrid['original_text']}")
                st.write(f"**Augmented Text:** {hybrid['augmented_text']}")
                st.write("**Provenance:**")
                st.json(hybrid["provenance"])
                st.write("**Metrics:**")
                st.json(hybrid["metrics"])
                image_path = hybrid["image_path"]
                if os.path.exists(image_path):
                    st.image(image_path, caption=f"Generated Image for Pair {i+1}")
                else:
                    st.error(f"Image file not found: {image_path}")

    except FileNotFoundError:
        st.error("Generated hybrid data not found.")
        st.error("Run the hybrid generation first.")
    except json.JSONDecodeError as e:
        st.error(f"Error parsing JSON data: {e}")

with tab4:
    st.write("Viewing generated Yelp reviews from data/generated_yelp_reviews.jsonl")

    try:
        with open("../data/generated_yelp_reviews.jsonl", "r", encoding="utf-8") as f:
            yelp_reviews = [json.loads(line) for line in f]

        st.write(f"Total reviews: {len(yelp_reviews)}")

        # Summary statistics
        if yelp_reviews:
            stars_count = {}
            for review in yelp_reviews:
                stars = review.get("stars", 0)
                stars_count[stars] = stars_count.get(stars, 0) + 1

            st.write("**Star Distribution:**")
            for star in sorted(stars_count.keys()):
                st.write(f"- {star}⭐: {stars_count[star]} reviews")

        # Display individual reviews
        for i, review in enumerate(
            yelp_reviews[:50]
        ):  # Limit to first 50 for performance
            stars = review.get("stars", 0)
            text = review.get("text", "")
            business_type = review.get("business_type", "restaurant")

            with st.expander(
                f"Review {i+1}: {stars}⭐ {business_type} - {text[:50]}..."
            ):
                st.write(f"**Stars:** {stars}⭐")
                st.write(f"**Business Type:** {business_type}")
                st.write(f"**Review Text:** {text}")

                # Show additional metadata if available
                if "sentiment_score" in review:
                    st.write(f"**Sentiment Score:** {review['sentiment_score']:.3f}")
                if "diversity_score" in review:
                    st.write(f"**Diversity Score:** {review['diversity_score']:.3f}")

        if len(yelp_reviews) > 50:
            st.info(
                f"Showing first 50 reviews out of {len(yelp_reviews)} total. Use the API directly for full dataset access."
            )

    except FileNotFoundError:
        st.error("Generated Yelp review data not found.")
        st.error("Run the Yelp review generation first.")
    except json.JSONDecodeError as e:
        st.error(f"Error parsing JSON data: {e}")

with tab5:
    # Initialize marketplace
    marketplace = DataForgeMarketplace()

    # Render marketplace page
    render_marketplace_page(marketplace)
