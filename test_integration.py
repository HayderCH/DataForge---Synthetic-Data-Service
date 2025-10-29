#!/usr/bin/env python3
"""
Integration test for DataForge API and Dashboard
Tests that both components can be imported and basic functionality works
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))


def test_imports():
    """Test that all required modules can be imported"""
    try:
        import src.api

        print("✓ API module imported successfully")

        import src.dashboard

        print("✓ Dashboard module imported successfully")

        from src.enhanced_batch_processor import EnhancedBatchProcessor

        print("✓ EnhancedBatchProcessor imported successfully")

        from src.review_quality_validator import ReviewQualityValidator

        print("✓ ReviewQualityValidator imported successfully")

        return True
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        return False


def test_api_initialization():
    """Test that API can be initialized"""
    try:
        from src.api import app

        print("✓ FastAPI app initialized successfully")
        return True
    except Exception as e:
        print(f"✗ API initialization failed: {e}")
        return False


def test_dashboard_initialization():
    """Test that dashboard can be initialized"""
    try:
        from src.dashboard import DataForgeDashboard

        DataForgeDashboard()
        print("✓ Dashboard class initialized successfully")
        return True
    except Exception as e:
        print(f"✗ Dashboard initialization failed: {e}")
        return False


def main():
    """Run all integration tests"""
    print("Running DataForge Integration Tests")
    print("=" * 40)

    tests = [
        ("Module Imports", test_imports),
        ("API Initialization", test_api_initialization),
        ("Dashboard Initialization", test_dashboard_initialization),
    ]

    passed = 0
    total = len(tests)

    for test_name, test_func in tests:
        print(f"\nRunning {test_name}...")
        if test_func():
            passed += 1
        else:
            print(f"FAILED: {test_name}")

    print("\n" + "=" * 40)
    print(f"Results: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 All integration tests passed!")
        return 0
    else:
        print("❌ Some tests failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
