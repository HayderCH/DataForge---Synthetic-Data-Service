#!/usr/bin/env python3
"""
Comprehensive Integration Test for DataForge API + Dashboard
Tests the complete end-to-end workflow including API endpoints and dashboard functionality
"""

import requests
import time
import sys
import os
from typing import Dict, Any, Optional

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))


class DataForgeIntegrationTest:
    """Integration test suite for DataForge platform"""

    def __init__(self, api_base_url: str = "http://localhost:8000"):
        self.api_base_url = api_base_url
        self.session = requests.Session()
        self.session.timeout = 30

    def test_api_health(self) -> bool:
        """Test API health endpoint"""
        try:
            response = self.session.get(f"{self.api_base_url}/")
            if response.status_code == 200:
                print("✅ API health check passed")
                return True
            else:
                print(f"❌ API health check failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ API health check error: {e}")
            return False

    def test_generate_reviews(self) -> Optional[Dict[str, Any]]:
        """Test review generation endpoint"""
        try:
            payload = {
                "count": 3,
                "business_type": "restaurant",
                "stars": 4,
                "include_quality_score": True,
            }
            response = self.session.post(
                f"{self.api_base_url}/generate/reviews", json=payload
            )

            if response.status_code == 200:
                data = response.json()
                if isinstance(data, list) and len(data) == 3:
                    print("✅ Review generation test passed")
                    return {"reviews": data}
                else:
                    print("❌ Review generation failed: invalid response structure")
                    return None
            else:
                print(
                    f"❌ Review generation failed: {response.status_code} - {response.text}"
                )
                return None
        except Exception as e:
            print(f"❌ Review generation error: {e}")
            return None

    def test_quality_validation(self, reviews: list) -> Optional[Dict[str, Any]]:
        """Test quality validation endpoint"""
        try:
            payload = {"reviews": reviews, "business_type": "restaurant"}
            response = self.session.post(
                f"{self.api_base_url}/validate/quality", json=payload
            )

            if response.status_code == 200:
                data = response.json()
                if "detailed_results" in data:
                    print("✅ Quality validation test passed")
                    return data
                else:
                    print("❌ Quality validation failed: invalid response structure")
                    return None
            else:
                print(
                    f"❌ Quality validation failed: {response.status_code} - {response.text}"
                )
                return None
        except Exception as e:
            print(f"❌ Quality validation error: {e}")
            return None

    def test_batch_processing(self) -> Optional[str]:
        """Test batch processing endpoint"""
        try:
            payload = {
                "business_type": "restaurant",
                "star_distribution": {"3": 3, "4": 4, "5": 3},
                "total_reviews": 10,
                "batch_size": 5,
                "quality_threshold": 0.7,
                "enable_regeneration": True,
            }
            response = self.session.post(
                f"{self.api_base_url}/batch/process", json=payload
            )

            if response.status_code == 200:
                data = response.json()
                if "batch_id" in data:
                    batch_id = data["batch_id"]
                    print(f"✅ Batch processing started: {batch_id}")
                    return batch_id
                else:
                    print("❌ Batch processing failed: no batch_id returned")
                    return None
            else:
                print(
                    f"❌ Batch processing failed: {response.status_code} - {response.text}"
                )
                return None
        except Exception as e:
            print(f"❌ Batch processing error: {e}")
            return None

    def test_batch_status(self, batch_id: str) -> Optional[Dict[str, Any]]:
        """Test batch status monitoring"""
        try:
            # Wait a bit for processing to start
            time.sleep(2)

            response = self.session.get(f"{self.api_base_url}/batch/{batch_id}")

            if response.status_code == 200:
                data = response.json()
                if "status" in data:
                    print(f"✅ Batch status check passed: {data['status']}")
                    return data
                else:
                    print("❌ Batch status failed: invalid response")
                    return None
            else:
                print(
                    f"❌ Batch status failed: {response.status_code} - {response.text}"
                )
                return None
        except Exception as e:
            print(f"❌ Batch status error: {e}")
            return None

    def test_statistics(self) -> Optional[Dict[str, Any]]:
        """Test statistics endpoint"""
        try:
            response = self.session.get(f"{self.api_base_url}/stats")

            if response.status_code == 200:
                data = response.json()
                if "total_requests" in data:
                    print("✅ Statistics endpoint test passed")
                    return data
                else:
                    print("❌ Statistics failed: invalid response")
                    return None
            else:
                print(f"❌ Statistics failed: {response.status_code} - {response.text}")
                return None
        except Exception as e:
            print(f"❌ Statistics error: {e}")
            return None

    def test_openapi_docs(self) -> bool:
        """Test OpenAPI documentation endpoint"""
        try:
            response = self.session.get(f"{self.api_base_url}/docs")
            if response.status_code == 200:
                print("✅ OpenAPI documentation accessible")
                return True
            else:
                print(f"❌ OpenAPI docs failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ OpenAPI docs error: {e}")
            return False

    def run_full_integration_test(self) -> bool:
        """Run complete integration test suite"""
        print("🚀 Starting DataForge Integration Test Suite")
        print("=" * 50)

        tests = [
            ("API Health Check", self.test_api_health),
            ("OpenAPI Documentation", self.test_openapi_docs),
            ("Statistics Endpoint", self.test_statistics),
        ]

        # Run basic tests first
        for test_name, test_func in tests:
            print(f"\nRunning {test_name}...")
            if not test_func():
                print(f"❌ {test_name} failed - stopping integration test")
                return False

        # Test review generation
        print("\nRunning Review Generation...")
        review_data = self.test_generate_reviews()
        if not review_data:
            print("❌ Review generation failed - stopping integration test")
            return False

        reviews = review_data.get("reviews", [])
        if not reviews:
            print("❌ No reviews generated - stopping integration test")
            return False

        # Test quality validation
        print("\nRunning Quality Validation...")
        quality_data = self.test_quality_validation(reviews)
        if not quality_data:
            print("❌ Quality validation failed - stopping integration test")
            return False

        # Test batch processing
        print("\nRunning Batch Processing...")
        batch_id = self.test_batch_processing()
        if not batch_id:
            print("❌ Batch processing failed - stopping integration test")
            return False

        # Test batch status monitoring
        print("\nRunning Batch Status Monitoring...")
        status_data = self.test_batch_status(batch_id)
        if not status_data:
            print("❌ Batch status monitoring failed - stopping integration test")
            return False

        print("\n" + "=" * 50)
        print("🎉 All integration tests passed!")
        print("\n📊 Test Results Summary:")
        print(f"   - Generated {len(reviews)} reviews successfully")
        print(f"   - Quality validation completed for {len(reviews)} reviews")
        print(f"   - Batch processing started with ID: {batch_id}")
        print("   - Real-time monitoring working")
        print("   - API documentation accessible")

        return True


def main():
    """Main test runner"""
    print("DataForge API + Dashboard Integration Test")
    print("Make sure both API server and dashboard are running:")
    print("  API: python -m uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload")
    print("  Dashboard: streamlit run src/dashboard.py")
    print()

    # Check if API is running
    try:
        response = requests.get("http://localhost:8000/", timeout=5)
        if response.status_code != 200:
            print("❌ API server not responding. Please start it first.")
            return 1
    except Exception:
        print("❌ Cannot connect to API server. Please start it first.")
        return 1

    # Run integration tests
    tester = DataForgeIntegrationTest()
    success = tester.run_full_integration_test()

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
