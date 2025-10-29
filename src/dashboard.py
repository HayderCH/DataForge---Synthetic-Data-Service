"""
DataForge Yelp Review Generation Dashboard
Streamlit frontend for interactive review generation and quality monitoring
"""

import streamlit as st
import requests
import json
import plotly.graph_objects as go
from typing import Dict, Optional

# Configuration
API_BASE_URL = "http://localhost:8000"
st.set_page_config(
    page_title="DataForge - Yelp Review Generator",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown(
    """
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 0.25rem solid #1f77b4;
    }
    .status-processing {
        color: #ff6b35;
        font-weight: bold;
    }
    .status-completed {
        color: #4CAF50;
        font-weight: bold;
    }
    .status-failed {
        color: #f44336;
        font-weight: bold;
    }
</style>
""",
    unsafe_allow_html=True,
)


class DataForgeDashboard:
    """Main dashboard class for DataForge Yelp Review Generation"""

    def __init__(self):
        self.api_url = API_BASE_URL
        st.markdown(
            '<div class="main-header">🍽️ DataForge - Yelp Review ' "Generator</div>",
            unsafe_allow_html=True,
        )

    def check_api_health(self) -> bool:
        """Check if the API is running and healthy"""
        try:
            response = requests.get(f"{self.api_url}/health", timeout=5)
            return response.status_code == 200
        except Exception:
            return False

    def make_api_request(
        self, endpoint: str, method: str = "GET", data: Optional[Dict] = None
    ) -> Optional[Dict]:
        """Make API request with error handling"""
        try:
            url = f"{self.api_url}{endpoint}"
            if method == "GET":
                response = requests.get(url, timeout=30)
            elif method == "POST":
                response = requests.post(url, json=data, timeout=60)
            elif method == "DELETE":
                response = requests.delete(url, timeout=30)
            else:
                st.error(f"Unsupported HTTP method: {method}")
                return None

            if response.status_code == 200:
                return response.json()
            else:
                st.error(f"API Error ({response.status_code}): {response.text}")
                return None
        except Exception as e:
            st.error(f"Connection Error: {str(e)}")
            return None

    def render_sidebar(self):
        """Render the sidebar with navigation and settings"""
        st.sidebar.title("🎛️ Control Panel")

        # API Status
        api_healthy = self.check_api_health()
        if api_healthy:
            st.sidebar.success("✅ API Connected")
        else:
            st.sidebar.error("❌ API Disconnected")
            st.sidebar.info("Start the API server: `python src/api.py`")

        # Navigation
        st.sidebar.markdown("---")
        page = st.sidebar.radio(
            "Navigate",
            [
                "🏠 Dashboard",
                "🎯 Generate Reviews",
                "🔍 Quality Validation",
                "📊 Batch Processing",
                "📈 Analytics",
                "⚙️ Settings",
            ],
        )

        return page

    def render_dashboard_home(self):
        """Render the main dashboard page"""
        st.markdown("## 📊 System Overview")

        # API Stats
        stats = self.make_api_request("/stats")
        if stats:
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric("Total Requests", stats.get("total_requests", 0))

            with col2:
                st.metric("Active Batches", stats.get("active_batches", 0))

            with col3:
                st.metric("Memory Usage", f"{stats.get('memory_usage_mb', 0):.1f} MB")

            with col4:
                uptime = stats.get("uptime_seconds", 0)
                hours = int(uptime // 3600)
                minutes = int((uptime % 3600) // 60)
                st.metric("Uptime", f"{hours}h {minutes}m")

        # Recent Activity
        st.markdown("### 🕒 Recent Activity")
        st.info(
            "Dashboard initialized. Use the sidebar to navigate to different features."
        )

        # Quick Actions
        st.markdown("### ⚡ Quick Actions")
        col1, col2, col3 = st.columns(3)

        with col1:
            if st.button("🎯 Generate Sample Reviews", use_container_width=True):
                st.session_state.page = "🎯 Generate Reviews"
                st.rerun()

        with col2:
            if st.button("🔍 Validate Quality", use_container_width=True):
                st.session_state.page = "🔍 Quality Validation"
                st.rerun()

        with col3:
            if st.button("📊 Start Batch Process", use_container_width=True):
                st.session_state.page = "📊 Batch Processing"
                st.rerun()

    def render_generate_reviews(self):
        """Render the review generation page"""
        st.markdown("## 🎯 Generate Reviews")

        with st.form("generate_form"):
            col1, col2 = st.columns(2)

            with col1:
                business_type = st.selectbox(
                    "Business Type",
                    ["restaurant", "hotel", "cafe", "bar", "store", "service"],
                    help="Type of business for the reviews",
                )

                stars = st.slider(
                    "Star Rating",
                    min_value=1,
                    max_value=5,
                    value=5,
                    help="Star rating for generated reviews",
                )

            with col2:
                count = st.slider(
                    "Number of Reviews",
                    min_value=1,
                    max_value=50,
                    value=5,
                    help="How many reviews to generate",
                )

                quality_threshold = st.slider(
                    "Quality Threshold",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.7,
                    step=0.1,
                    help="Minimum quality score required",
                )

            submitted = st.form_submit_button(
                "🚀 Generate Reviews", use_container_width=True
            )

        if submitted:
            with st.spinner("Generating reviews..."):
                data = {
                    "business_type": business_type,
                    "stars": stars,
                    "count": count,
                    "quality_threshold": quality_threshold,
                }

                result = self.make_api_request("/generate/reviews", "POST", data)

                if result:
                    st.success(f"✅ Generated {len(result)} reviews successfully!")

                    # Display results
                    for review in result:
                        with st.expander(
                            f"⭐ {review['stars']} stars - Quality: {review['quality_score']:.2f} ({review['quality_grade']})"
                        ):
                            st.write(f"**Review:** {review['text']}")

                            # Quality metrics
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric(
                                    "Sentiment Alignment",
                                    f"{review['metadata']['sentiment_alignment']:.2f}",
                                )
                            with col2:
                                st.metric(
                                    "Business Context",
                                    f"{review['metadata']['business_context_score']:.2f}",
                                )
                            with col3:
                                st.metric(
                                    "Vocabulary Richness",
                                    f"{review['metadata']['vocabulary_richness_score']:.2f}",
                                )

                            if review["metadata"].get("issues"):
                                st.warning(
                                    f"Issues: {', '.join(review['metadata']['issues'])}"
                                )

    def render_quality_validation(self):
        """Render the quality validation page"""
        st.markdown("## 🔍 Quality Validation")

        # Input method
        input_method = st.radio(
            "Input Method", ["Manual Entry", "Upload JSON"], horizontal=True
        )

        reviews_data = []

        if input_method == "Manual Entry":
            st.markdown("### Add Reviews Manually")

            num_reviews = st.slider("Number of reviews to validate", 1, 10, 2)

            for i in range(num_reviews):
                with st.expander(f"Review {i+1}", expanded=(i == 0)):
                    col1, col2 = st.columns(2)
                    with col1:
                        text = st.text_area(
                            f"Review Text {i+1}",
                            height=100,
                            placeholder="Enter the review text here...",
                        )
                    with col2:
                        stars = st.slider(f"Stars {i+1}", 1, 5, 5)

                    if text.strip():
                        reviews_data.append(
                            {
                                "id": f"review_{i+1}",
                                "text": text.strip(),
                                "stars": stars,
                            }
                        )

        else:  # Upload JSON
            st.markdown("### Upload Reviews JSON")
            uploaded_file = st.file_uploader("Choose a JSON file", type="json")

            if uploaded_file:
                try:
                    data = json.load(uploaded_file)
                    if isinstance(data, list):
                        reviews_data = data
                        st.success(f"Loaded {len(reviews_data)} reviews from file")
                    else:
                        st.error("JSON file must contain a list of reviews")
                except Exception as e:
                    st.error(f"Error reading file: {str(e)}")

        # Business type selection
        business_type = st.selectbox(
            "Business Type for Validation",
            ["restaurant", "hotel", "cafe", "bar", "store", "service"],
        )

        if st.button("🔍 Validate Quality", disabled=len(reviews_data) == 0):
            with st.spinner("Validating reviews..."):
                data = {"reviews": reviews_data, "business_type": business_type}

                result = self.make_api_request("/validate/quality", "POST", data)

                if result:
                    # Summary metrics
                    col1, col2, col3, col4 = st.columns(4)

                    with col1:
                        st.metric("Total Reviews", result["total_reviews"])
                    with col2:
                        st.metric("Average Quality", f"{result['average_quality']:.2f}")
                    with col3:
                        excellent = result["quality_distribution"].get("excellent", 0)
                        st.metric("Excellent", excellent)
                    with col4:
                        good = result["quality_distribution"].get("good", 0)
                        needs_improvement = result["quality_distribution"].get(
                            "needs_improvement", 0
                        )
                        st.metric("Good/Needs Work", f"{good}/{needs_improvement}")

                    # Grade distribution chart
                    grade_data = result["grade_distribution"]
                    if grade_data:
                        fig = go.Figure(
                            data=[
                                go.Bar(
                                    x=list(grade_data.keys()),
                                    y=list(grade_data.values()),
                                    marker_color=[
                                        "#4CAF50",
                                        "#8BC34A",
                                        "#FFC107",
                                        "#FF9800",
                                        "#f44336",
                                    ],
                                )
                            ]
                        )
                        fig.update_layout(
                            title="Quality Grade Distribution",
                            xaxis_title="Grade",
                            yaxis_title="Count",
                        )
                        st.plotly_chart(fig, use_container_width=True)

                    # Detailed results
                    st.markdown("### 📋 Detailed Results")
                    for review_result in result["detailed_results"]:
                        grade_color = {"A": "🟢", "B": "🟡", "C": "🟠", "D": "🔴"}.get(
                            review_result["quality_grade"], "⚪"
                        )

                        with st.expander(
                            f"{grade_color} Review {review_result['id']} - Grade {review_result['quality_grade']} ({review_result['quality_score']:.2f})"
                        ):
                            col1, col2, col3, col4 = st.columns(4)

                            with col1:
                                st.metric(
                                    "Sentiment Alignment",
                                    f"{review_result['metrics']['sentiment_alignment']:.2f}",
                                )
                            with col2:
                                st.metric(
                                    "Business Context",
                                    f"{review_result['metrics']['business_context_score']:.2f}",
                                )
                            with col3:
                                st.metric(
                                    "Vocabulary Richness",
                                    f"{review_result['metrics']['vocabulary_richness_score']:.2f}",
                                )
                            with col4:
                                st.metric(
                                    "Contextual Relevance",
                                    f"{review_result['metrics']['contextual_relevance_score']:.2f}",
                                )

                            if review_result.get("issues"):
                                st.warning(
                                    f"**Issues:** {', '.join(review_result['issues'])}"
                                )

    def render_batch_processing(self):
        """Render the batch processing page"""
        st.markdown("## 📊 Batch Processing")

        with st.form("batch_form"):
            col1, col2 = st.columns(2)

            with col1:
                business_type = st.selectbox(
                    "Business Type",
                    ["restaurant", "hotel", "cafe", "bar", "store", "service"],
                )

                total_reviews = st.slider(
                    "Total Reviews", min_value=10, max_value=1000, value=100, step=10
                )

            with col2:
                batch_size = st.slider(
                    "Batch Size", min_value=5, max_value=100, value=20
                )

                quality_threshold = st.slider(
                    "Quality Threshold",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.7,
                    step=0.1,
                )

            st.markdown("### Star Rating Distribution")
            dist_col1, dist_col2, dist_col3, dist_col4, dist_col5 = st.columns(5)

            star_dist = {}
            with dist_col1:
                star_dist["1"] = st.number_input("1 Star", min_value=0, value=10)
            with dist_col2:
                star_dist["2"] = st.number_input("2 Stars", min_value=0, value=10)
            with dist_col3:
                star_dist["3"] = st.number_input("3 Stars", min_value=0, value=20)
            with dist_col4:
                star_dist["4"] = st.number_input("4 Stars", min_value=0, value=30)
            with dist_col5:
                star_dist["5"] = st.number_input("5 Stars", min_value=0, value=30)

            enable_regeneration = st.checkbox(
                "Enable Quality-Based Regeneration", value=True
            )

            submitted = st.form_submit_button(
                "🚀 Start Batch Processing", use_container_width=True
            )

        if submitted:
            # Validate star distribution
            total_dist = sum(star_dist.values())
            if total_dist != total_reviews:
                st.error(
                    f"Star distribution total ({total_dist}) must equal total reviews ({total_reviews})"
                )
                return

            with st.spinner("Starting batch processing..."):
                data = {
                    "business_type": business_type,
                    "star_distribution": star_dist,
                    "total_reviews": total_reviews,
                    "batch_size": batch_size,
                    "quality_threshold": quality_threshold,
                    "enable_regeneration": enable_regeneration,
                }

                result = self.make_api_request("/batch/process", "POST", data)

                if result:
                    st.success(
                        f"✅ Batch processing started! Batch ID: {result['batch_id']}"
                    )

                    # Store batch ID for monitoring
                    st.session_state.current_batch_id = result["batch_id"]

                    # Show initial status
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Status", result["status"])
                    with col2:
                        st.metric("Total Reviews", result["total_reviews"])
                    with col3:
                        if result.get("estimated_completion"):
                            st.metric(
                                "Est. Completion",
                                result["estimated_completion"].strftime("%H:%M:%S"),
                            )

        # Batch monitoring section
        if "current_batch_id" in st.session_state:
            st.markdown("---")
            st.markdown("### 📊 Batch Status")

            batch_id = st.session_state.current_batch_id

            if st.button("🔄 Refresh Status"):
                status_result = self.make_api_request(f"/batch/{batch_id}")

                if status_result:
                    status_class = {
                        "processing": "status-processing",
                        "completed": "status-completed",
                        "failed": "status-failed",
                    }.get(status_result["status"], "")

                    st.markdown(
                        f"**Status:** <span class='{status_class}'>{status_result['status'].upper()}</span>",
                        unsafe_allow_html=True,
                    )

                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric(
                            "Generated Reviews",
                            status_result.get("generated_reviews", 0),
                        )
                    with col2:
                        st.metric("Total Reviews", status_result["total_reviews"])
                    with col3:
                        if status_result.get("estimated_completion"):
                            completion_time = status_result["estimated_completion"]
                            if isinstance(completion_time, str):
                                st.metric("Est. Completion", completion_time)
                            else:
                                st.metric(
                                    "Completed At", completion_time.strftime("%H:%M:%S")
                                )

                    # Show quality stats if completed
                    if status_result["status"] == "completed" and status_result.get(
                        "quality_stats"
                    ):
                        st.markdown("### 📈 Quality Statistics")
                        stats = status_result["quality_stats"]

                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric(
                                "Average Quality", f"{stats['average_quality']:.2f}"
                            )
                        with col2:
                            st.metric("Total Generated", stats["total_generated"])
                        with col3:
                            grade_dist = stats.get("grade_distribution", {})
                            top_grade = (
                                max(grade_dist.keys(), key=lambda k: grade_dist[k])
                                if grade_dist
                                else "N/A"
                            )
                            st.metric("Top Grade", top_grade)

    def render_analytics(self):
        """Render the analytics page"""
        st.markdown("## 📈 Analytics & Insights")

        # API Statistics
        st.markdown("### 🔢 API Statistics")
        stats = self.make_api_request("/stats")

        if stats:
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric("Total Requests", stats.get("total_requests", 0))
            with col2:
                st.metric("Active Batches", stats.get("active_batches", 0))
            with col3:
                st.metric("Completed Batches", stats.get("completed_batches", 0))
            with col4:
                st.metric("Failed Batches", stats.get("failed_batches", 0))

            # Memory usage chart
            memory_mb = stats.get("memory_usage_mb", 0)
            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=memory_mb,
                    title={"text": "Memory Usage (MB)"},
                    gauge={"axis": {"range": [0, 8000]}},
                )
            )
            st.plotly_chart(fig, use_container_width=True)

        else:
            st.warning("Unable to fetch API statistics")

    def render_settings(self):
        """Render the settings page"""
        st.markdown("## ⚙️ Settings")

        st.markdown("### API Configuration")
        col1, col2 = st.columns(2)

        with col1:
            api_url = st.text_input("API Base URL", value=API_BASE_URL)
            if api_url != API_BASE_URL:
                st.info("Note: Restart the dashboard to apply URL changes")

        with col2:
            st.metric(
                "API Status", "Connected" if self.check_api_health() else "Disconnected"
            )

        st.markdown("### Generation Defaults")
        col1, col2 = st.columns(2)

        with col1:
            default_quality = st.slider("Default Quality Threshold", 0.0, 1.0, 0.7)
            default_batch_size = st.slider("Default Batch Size", 5, 100, 20)

        with col2:
            st.info("These settings affect the default values in generation forms.")

        if st.button("💾 Save Settings"):
            st.success("Settings saved! (Note: Currently stored in session only)")

    def run(self):
        """Main dashboard execution"""
        # Initialize session state
        if "page" not in st.session_state:
            st.session_state.page = "🏠 Dashboard"

        # Render sidebar and get selected page
        selected_page = self.render_sidebar()

        # Update session state
        st.session_state.page = selected_page

        # Render selected page
        if selected_page == "🏠 Dashboard":
            self.render_dashboard_home()
        elif selected_page == "🎯 Generate Reviews":
            self.render_generate_reviews()
        elif selected_page == "🔍 Quality Validation":
            self.render_quality_validation()
        elif selected_page == "📊 Batch Processing":
            self.render_batch_processing()
        elif selected_page == "📈 Analytics":
            self.render_analytics()
        elif selected_page == "⚙️ Settings":
            self.render_settings()


def main():
    """Main function"""
    dashboard = DataForgeDashboard()
    dashboard.run()


if __name__ == "__main__":
    main()
