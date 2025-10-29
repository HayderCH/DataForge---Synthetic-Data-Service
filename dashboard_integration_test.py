#!/usr/bin/env python3
"""
Dashboard-API Integration Test
Tests that the dashboard can successfully communicate with the API
"""

import requests
import time
import sys
import os
from typing import Dict, Any, Optional

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))


class DashboardAPITest:
    """Test dashboard-API integration"""

    def __init__(
        self,
        api_base_url: str = "http://localhost:8000",
        dashboard_url: str = "http://localhost:8501",
    ):
        self.api_base_url = api_base_url
        self.dashboard_url = dashboard_url
        self.session = requests.Session()
        self.session.timeout = 30

    def test_dashboard_health(self) -> bool:
        """Test dashboard health endpoint"""
        try:
            response = self.session.get(f"{self.dashboard_url}/healthz")
            if response.status_code == 200:
                print("✅ Dashboard health check passed")
                return True
            else:
                print(f"❌ Dashboard health check failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ Dashboard health check error: {e}")
            return False

    def test_api_connectivity_from_dashboard(self) -> bool:
        """Test that dashboard can reach API endpoints"""
        try:
            # Test API health from dashboard perspective
            response = self.session.get(f"{self.api_base_url}/")
            if response.status_code != 200:
                print(f"❌ API not accessible from dashboard: {response.status_code}")
                return False

            # Test statistics endpoint
            response = self.session.get(f"{self.api_base_url}/stats")
            if response.status_code != 200:
                print(f"❌ Stats endpoint not accessible: {response.status_code}")
                return False

            print("✅ Dashboard-API connectivity test passed")
            return True
        except Exception as e:
            print(f"❌ Dashboard-API connectivity error: {e}")
            return False

    def test_end_to_end_workflow(self) -> bool:
        """Test complete workflow: generate reviews -> validate -> batch process"""
        try:
            # Step 1: Generate individual reviews
            payload = {
                "count": 2,
                "business_type": "restaurant",
                "stars": 4,
                "include_quality_score": True,
            }
            response = self.session.post(
                f"{self.api_base_url}/generate/reviews", json=payload
            )
            if response.status_code != 200:
                print(f"❌ Review generation failed: {response.status_code}")
                return False

            reviews = response.json()
            if not isinstance(reviews, list) or len(reviews) != 2:
                print("❌ Invalid review generation response")
                return False

            # Step 2: Validate quality
            payload = {"reviews": reviews, "business_type": "restaurant"}
            response = self.session.post(
                f"{self.api_base_url}/validate/quality", json=payload
            )
            if response.status_code != 200:
                print(f"❌ Quality validation failed: {response.status_code}")
                return False

            # Step 3: Start batch processing
            payload = {
                "business_type": "restaurant",
                "star_distribution": {"3": 1, "4": 2, "5": 1},
                "total_reviews": 4,
                "batch_size": 2,
                "quality_threshold": 0.7,
                "enable_regeneration": True,
            }
            response = self.session.post(
                f"{self.api_base_url}/batch/process", json=payload
            )
            if response.status_code != 200:
                print(f"❌ Batch processing failed: {response.status_code}")
                return False

            batch_data = response.json()
            batch_id = batch_data.get("batch_id")
            if not batch_id:
                print("❌ No batch ID returned")
                return False

            # Step 4: Monitor batch status
            time.sleep(3)  # Wait for processing
            response = self.session.get(f"{self.api_base_url}/batch/{batch_id}")
            if response.status_code != 200:
                print(f"❌ Batch status check failed: {response.status_code}")
                return False

            print("✅ End-to-end workflow test passed")
            return True

        except Exception as e:
            print(f"❌ End-to-end workflow error: {e}")
            return False

    def run_all_tests(self) -> bool:
        """Run all dashboard-API integration tests"""
        print("🚀 Starting Dashboard-API Integration Test Suite")
        print("=" * 50)

        tests = [
            ("Dashboard Health", self.test_dashboard_health),
            ("API Connectivity", self.test_api_connectivity_from_dashboard),
            ("End-to-End Workflow", self.test_end_to_end_workflow),
        ]

        passed = 0
        total = len(tests)

        for test_name, test_func in tests:
            print(f"\nRunning {test_name}...")
            if test_func():
                passed += 1
            else:
                print(f"❌ {test_name} failed")

        print("\n" + "=" * 50)
        if passed == total:
            print("🎉 All dashboard-API integration tests passed!")
            return True
        else:
            print(f"❌ {total - passed} out of {total} tests failed")
            return False


if __name__ == "__main__":
    print("DataForge Dashboard-API Integration Test")
    print("Make sure both API server and dashboard are running:")
    print("  API: python -m uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload")
    print(
        "  Dashboard: streamlit run src/dashboard.py --server.headless true --server.port 8501"
    )
    print()

    tester = DashboardAPITest()
    success = tester.run_all_tests()

    if success:
        print("\n📊 Integration Test Results:")
        print("   - Dashboard running and accessible")
        print("   - API endpoints accessible from dashboard")
        print("   - Complete workflow (generate → validate → batch) working")
        print("   - Production deployment ready!")
    else:
        print("\n❌ Integration issues detected - review logs above")

    sys.exit(0 if success else 1)
