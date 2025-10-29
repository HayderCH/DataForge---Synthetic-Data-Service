#!/usr/bin/env python3
"""
Yelp Dataset Acquisition and Processing Script

This script downloads the Yelp Open Dataset and creates a
stratified 100K sample for DataForge synthetic data generation.

Requirements:
- Python 3.8+
- pandas
- numpy
- tqdm

Usage:
1. Download the Yelp dataset manually from:
   https://www.yelp.com/dataset/download
2. Place the downloaded file in data/yelp/
3. Run this script: python src/yelp_data_acquisition.py
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
import zipfile
from tqdm import tqdm


class YelpDataManager:
    def __init__(self, data_dir: str = "data/yelp"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)

        # Dataset URLs and paths
        self.dataset_url = "https://www.yelp.com/dataset/download"
        self.archive_path = self.data_dir / "yelp_dataset.zip"
        self.extracted_dir = self.data_dir / "yelp_dataset"
        self.reviews_path = self.extracted_dir / "yelp_academic_dataset_review.json"
        self.sample_path = self.data_dir / "yelp_reviews_100k.jsonl"

        # Target sample size
        self.target_size = 100000

    def download_dataset(self):
        """Check if Yelp dataset is available (already downloaded)"""
        print("📥 Checking Yelp Open Dataset...")

        # Check if already extracted
        if self.reviews_path.exists():
            print("✅ Dataset already extracted and available")
            return True

        # Check if tar file exists
        if self.archive_path.exists():
            print("📦 Found tar archive, will extract...")
            return True

        print("❌ Dataset not found. Please download from:")
        print("   https://www.yelp.com/dataset/download")
        print("   Place as: data/yelp/Yelp-JSON/Yelp JSON/yelp_dataset.tar")
        return False

    def extract_dataset(self):
        """Extract the downloaded archive if not already extracted"""
        if self.reviews_path.exists():
            print("✅ Dataset already extracted")
            return True

        if not self.archive_path.exists():
            print("❌ Archive file not found.")
            return False

        print("📦 Extracting dataset...")
        try:
            import tarfile

            with tarfile.open(self.archive_path, "r") as tar_ref:
                tar_ref.extractall(self.extracted_dir)
            print("✅ Extraction complete")
            return True
        except Exception as e:
            print(f"❌ Extraction failed: {e}")
            return False

    def analyze_full_dataset(self):
        """Analyze the full dataset to understand star rating distribution"""
        if not self.reviews_path.exists():
            print("❌ Reviews file not found. Please extract the dataset first.")
            return None

        print("📊 Analyzing full dataset distribution...")

        star_counts = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
        total_reviews = 0

        # Count reviews by star rating (streaming to handle large file)
        with open(self.reviews_path, "r", encoding="utf-8") as f:
            for line in tqdm(f, desc="Counting reviews"):
                try:
                    review = json.loads(line)
                    stars = review.get("stars", 0)
                    if stars in star_counts:
                        star_counts[stars] += 1
                    total_reviews += 1
                except json.JSONDecodeError:
                    continue

        print("📈 Full dataset statistics:")
        print(f"   Total reviews: {total_reviews:,}")
        for stars in range(1, 6):
            count = star_counts[stars]
            percentage = (count / total_reviews) * 100
            print(f"   {stars}-star reviews: {count:,} ({percentage:.1f}%)")

        return star_counts, total_reviews

    def create_stratified_sample(self, star_counts, total_reviews):
        """Create a stratified sample maintaining original proportions"""
        print(f"🎯 Creating stratified {self.target_size:,} review sample...")

        # Calculate target counts for each star rating
        target_counts = {}
        for stars in range(1, 6):
            proportion = star_counts[stars] / total_reviews
            target_counts[stars] = int(self.target_size * proportion)

        # Adjust to exactly hit target size
        total_target = sum(target_counts.values())
        diff = self.target_size - total_target
        # Add extra to 5-star (most common)
        target_counts[5] += diff

        print("🎯 Target sample distribution:")
        for stars in range(1, 6):
            print(f"   {stars}-star reviews: {target_counts[stars]:,}")

        # Sample reviews
        collected_reviews = {stars: [] for stars in range(1, 6)}
        current_counts = {stars: 0 for stars in range(1, 6)}

        with open(self.reviews_path, "r", encoding="utf-8") as f:
            for line in tqdm(f, desc="Sampling reviews"):
                try:
                    review = json.loads(line)
                    stars = review.get("stars", 0)

                    if (
                        stars in collected_reviews
                        and current_counts[stars] < target_counts[stars]
                    ):
                        collected_reviews[stars].append(review)
                        current_counts[stars] += 1

                    # Check if we have enough of all categories
                    if all(current_counts[s] >= target_counts[s] for s in range(1, 6)):
                        break

                except json.JSONDecodeError:
                    continue

        # Combine all collected reviews
        all_reviews = []
        for stars in range(1, 6):
            all_reviews.extend(collected_reviews[stars])

        # Shuffle to mix star ratings
        np.random.shuffle(all_reviews)

        print(f"✅ Collected {len(all_reviews):,} reviews")

        return all_reviews

    def save_sample(self, reviews):
        """Save the sample to JSONL format"""
        print(f"💾 Saving sample to {self.sample_path}...")

        with open(self.sample_path, "w", encoding="utf-8") as f:
            for review in reviews:
                json.dump(review, f, ensure_ascii=False)
                f.write("\n")

        print("✅ Sample saved successfully")

        # Generate statistics
        self.generate_sample_stats(reviews)

    def generate_sample_stats(self, reviews):
        """Generate statistics for the sample"""
        df = pd.DataFrame(reviews)

        stats_path = self.data_dir / "sample_statistics.txt"
        with open(stats_path, "w", encoding="utf-8") as f:
            f.write("Yelp Reviews 100K Sample Statistics\n")
            f.write("=" * 40 + "\n\n")
            f.write(f"Total reviews: {len(reviews):,}\n\n")
            f.write("Star rating distribution:\n")
            star_dist = df["stars"].value_counts().sort_index()
            for stars, count in star_dist.items():
                percentage = (count / len(reviews)) * 100
                f.write(f"  {stars} stars: {count:,} ({percentage:.1f}%)\n")
            f.write("\n")
            f.write("Text length statistics:\n")
            text_lengths = df["text"].str.len()
            f.write(f"  Mean length: {text_lengths.mean():.1f} characters\n")
            f.write(f"  Median length: {text_lengths.median():.1f} characters\n")
            f.write(f"  Min length: {text_lengths.min()} characters\n")
            f.write(f"  Max length: {text_lengths.max()} characters\n")
            f.write("\n")
            f.write(f"Sample saved to: {self.sample_path}\n")

        print(f"📊 Statistics saved to {stats_path}")

    def run_pipeline(self):
        """Run the complete data acquisition and sampling pipeline"""
        print("🚀 Starting Yelp Dataset Acquisition Pipeline")
        print("=" * 50)

        # Step 1: Download (manual for now)
        if not self.download_dataset():
            return

        # Step 2: Extract
        if not self.extract_dataset():
            return

        # Step 3: Analyze distribution
        result = self.analyze_full_dataset()
        if result is None:
            return

        star_counts, total_reviews = result

        # Step 4: Create stratified sample
        reviews = self.create_stratified_sample(star_counts, total_reviews)

        # Step 5: Save sample
        self.save_sample(reviews)

        print("\n🎉 Pipeline complete!")
        print(f"📁 Sample available at: {self.sample_path}")
        print(f"📊 Statistics available at: {self.data_dir}/sample_statistics.txt")


if __name__ == "__main__":
    manager = YelpDataManager()
    manager.run_pipeline()

    def __init__(self, data_dir: str = "data/yelp"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)

        # Dataset URLs and paths
        self.dataset_url = "https://www.yelp.com/dataset/download"
        self.archive_path = self.data_dir / "yelp_dataset.zip"
        self.extracted_dir = self.data_dir / "yelp_dataset"
        self.reviews_path = self.extracted_dir / "yelp_academic_dataset_review.json"
        self.sample_path = self.data_dir / "yelp_reviews_100k.jsonl"

        # Target sample size
        self.target_size = 100000

    def download_dataset(self):
        """Download the Yelp dataset archive"""
        print("📥 Downloading Yelp Open Dataset...")
        print(
            "⚠️  Note: You may need to manually download from https://www.yelp.com/dataset/download"
        )
        print("   Place the downloaded file as: data/yelp/yelp_dataset.zip")
        print("   Then run this script again.")

        # For now, we'll assume manual download
        # In production, this would handle the download
        if not self.archive_path.exists():
            print(f"❌ Archive not found at {self.archive_path}")
            print("Please download manually and place in the correct location.")
            return False

        return True

    def extract_dataset(self):
        """Extract the downloaded archive"""
        if not self.archive_path.exists():
            print("❌ Archive file not found. Please download first.")
            return False

        print("📦 Extracting dataset...")
        try:
            with zipfile.ZipFile(self.archive_path, "r") as zip_ref:
                zip_ref.extractall(self.extracted_dir)
            print("✅ Extraction complete")
            return True
        except Exception as e:
            print(f"❌ Extraction failed: {e}")
            return False

    def analyze_full_dataset(self):
        """Analyze the full dataset to understand star rating distribution"""
        if not self.reviews_path.exists():
            print("❌ Reviews file not found. Please extract the dataset first.")
            return None

        print("📊 Analyzing full dataset distribution...")

        star_counts = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
        total_reviews = 0

        # Count reviews by star rating (streaming to handle large file)
        with open(self.reviews_path, "r", encoding="utf-8") as f:
            for line in tqdm(f, desc="Counting reviews"):
                try:
                    review = json.loads(line)
                    stars = review.get("stars", 0)
                    if stars in star_counts:
                        star_counts[stars] += 1
                    total_reviews += 1
                except json.JSONDecodeError:
                    continue

        print("📈 Full dataset statistics:")
        print(f"   Total reviews: {total_reviews:,}")
        for stars in range(1, 6):
            count = star_counts[stars]
            percentage = (count / total_reviews) * 100
            print(f"   {stars}-star reviews: {count:,} ({percentage:.1f}%)")

        return star_counts, total_reviews

    def create_stratified_sample(self, star_counts, total_reviews):
        """Create a stratified sample maintaining original proportions"""
        print(f"🎯 Creating stratified {self.target_size:,} review sample...")

        # Calculate target counts for each star rating
        target_counts = {}
        for stars in range(1, 6):
            proportion = star_counts[stars] / total_reviews
            target_counts[stars] = int(self.target_size * proportion)

        # Adjust to exactly hit target size
        total_target = sum(target_counts.values())
        diff = self.target_size - total_target
        # Add extra to 5-star (most common)
        target_counts[5] += diff

        print("🎯 Target sample distribution:")
        for stars in range(1, 6):
            print(f"   {stars}-star reviews: {target_counts[stars]:,}")

        # Sample reviews
        collected_reviews = {stars: [] for stars in range(1, 6)}
        current_counts = {stars: 0 for stars in range(1, 6)}

        with open(self.reviews_path, "r", encoding="utf-8") as f:
            for line in tqdm(f, desc="Sampling reviews"):
                try:
                    review = json.loads(line)
                    stars = review.get("stars", 0)

                    if (
                        stars in collected_reviews
                        and current_counts[stars] < target_counts[stars]
                    ):
                        collected_reviews[stars].append(review)
                        current_counts[stars] += 1

                    # Check if we have enough of all categories
                    if all(current_counts[s] >= target_counts[s] for s in range(1, 6)):
                        break

                except json.JSONDecodeError:
                    continue

        # Combine all collected reviews
        all_reviews = []
        for stars in range(1, 6):
            all_reviews.extend(collected_reviews[stars])

        # Shuffle to mix star ratings
        np.random.shuffle(all_reviews)

        print(f"✅ Collected {len(all_reviews):,} reviews")

        return all_reviews

    def save_sample(self, reviews):
        """Save the sample to JSONL format"""
        print(f"💾 Saving sample to {self.sample_path}...")

        with open(self.sample_path, "w", encoding="utf-8") as f:
            for review in reviews:
                json.dump(review, f, ensure_ascii=False)
                f.write("\n")

        print("✅ Sample saved successfully")

        # Generate statistics
        self.generate_sample_stats(reviews)

    def generate_sample_stats(self, reviews):
        """Generate statistics for the sample"""
        df = pd.DataFrame(reviews)

        stats_path = self.data_dir / "sample_statistics.txt"
        with open(stats_path, "w", encoding="utf-8") as f:
            f.write("Yelp Reviews 100K Sample Statistics\n")
            f.write("=" * 40 + "\n\n")
            f.write(f"Total reviews: {len(reviews):,}\n\n")
            f.write("Star rating distribution:\n")
            star_dist = df["stars"].value_counts().sort_index()
            for stars, count in star_dist.items():
                percentage = (count / len(reviews)) * 100
                f.write(f"  {stars} stars: {count:,} ({percentage:.1f}%)\n")
            f.write("\n")
            f.write("Text length statistics:\n")
            text_lengths = df["text"].str.len()
            f.write(f"  Mean length: {text_lengths.mean():.1f} characters\n")
            f.write(f"  Median length: {text_lengths.median():.1f} characters\n")
            f.write(f"  Min length: {text_lengths.min()} characters\n")
            f.write(f"  Max length: {text_lengths.max()} characters\n")
            f.write("\n")
            f.write(f"Sample saved to: {self.sample_path}\n")

        print(f"📊 Statistics saved to {stats_path}")

    def run_pipeline(self):
        """Run the complete data acquisition and sampling pipeline"""
        print("🚀 Starting Yelp Dataset Acquisition Pipeline")
        print("=" * 50)

        # Step 1: Download (manual for now)
        if not self.download_dataset():
            return

        # Step 2: Extract
        if not self.extract_dataset():
            return

        # Step 3: Analyze distribution
        result = self.analyze_full_dataset()
        if result is None:
            return

        star_counts, total_reviews = result

        # Step 4: Create stratified sample
        reviews = self.create_stratified_sample(star_counts, total_reviews)

        # Step 5: Save sample
        self.save_sample(reviews)

        print("\n🎉 Pipeline complete!")
        print(f"📁 Sample available at: {self.sample_path}")
        print(f"📊 Statistics available at: {self.data_dir}/sample_statistics.txt")


if __name__ == "__main__":
    manager = YelpDataManager()
    manager.run_pipeline()
