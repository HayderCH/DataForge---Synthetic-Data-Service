#!/usr/bin/env python3
"""
Advanced Synthetic Spam Generator for DataForge
Creates diverse, realistic spam patterns for better model training.
"""

import json
import random
import string
from typing import List, Dict, Any


class SpamGenerator:
    """Generates diverse synthetic spam messages."""

    def __init__(self):
        self.templates = self._load_templates()

    def _load_templates(self) -> Dict[str, List[str]]:
        """Load spam templates by category."""
        return {
            "financial": [
                "URGENT: Your {bank} account has been suspended. Verify now: {url}",
                "ALERT: Unusual activity on your {card_type} ending in {digits}. Secure account: {url}",
                "WINNER! You've won ${amount} from {lottery}. Claim prize: {phone}",
                "Your {bank} account balance: ${amount}. Transfer funds immediately: {url}",
                "CREDIT APPROVED: ${amount} loan available. No credit check! Apply: {url}",
                "INVESTMENT OPPORTUNITY: Make {percentage}% returns daily. Limited spots: {url}",
                "PAYMENT OVERDUE: ${amount} owed to IRS. Avoid penalties: {phone}",
                "BANK TRANSFER: ${amount} deposited to your account. Confirm: {url}",
            ],
            "promotional": [
                "FREE {product}! Limited time offer. Order now: {url}",
                "EXCLUSIVE DEAL: {discount}% off {product}. Use code {code}: {url}",
                "FLASH SALE: {product} at {discount}% off! Ends in {hours} hours: {url}",
                "NEW ARRIVAL: {product} now available. Shop today: {url}",
                "BEST PRICE: {product} for only ${price}. Buy now: {url}",
                "LIMITED STOCK: {product} selling fast. Order before {time}: {url}",
                "CUSTOMER FAVORITE: {product} rated {rating}/5 stars. Get yours: {url}",
                "TODAY ONLY: Free shipping on {product}. Use code {code}: {url}",
            ],
            "phishing": [
                "SECURITY ALERT: Your {service} password expires in 24 hours. Reset: {url}",
                "ACCOUNT VERIFICATION: Confirm your {service} identity: {url}",
                "EMAIL UPDATE: Verify your email address for {service}: {url}",
                "LOGIN REQUIRED: Unusual login attempt detected. Verify: {url}",
                "ACCOUNT SUSPENDED: Reactivate your {service} account: {url}",
                "SECURITY CHECK: Confirm your identity for {service}: {url}",
                "PASSWORD RESET: Your {service} password has been compromised: {url}",
                "ACCOUNT RECOVERY: Restore access to your {service} account: {url}",
            ],
            "health": [
                "LOSE {weight}lbs IN {weeks} WEEKS! Doctor approved: {url}",
                "VIAGRA {discount}% OFF! Discreet shipping. Order: {url}",
                "NATURAL CURE for {condition}. Results guaranteed: {url}",
                "ANTI-AGING BREAKTHROUGH: Look {years} years younger: {url}",
                "DIET PILLS: Lose weight fast without exercise: {url}",
                "HAIR REGROWTH: Restore your hair in {weeks} weeks: {url}",
                "JOINT PAIN RELIEF: Stop suffering. Try now: {url}",
                "BLOOD PRESSURE SOLUTION: Lower BP naturally: {url}",
            ],
            "tech_support": [
                "VIRUS ALERT: Your computer is infected! Download fix: {url}",
                "WINDOWS SECURITY: Critical update required. Install now: {url}",
                "TECH SUPPORT: Your PC needs immediate attention. Call {phone}",
                "MALWARE DETECTED: Remove viruses now. Download cleaner: {url}",
                "SYSTEM ERROR: Fix blue screen issues. Get help: {url}",
                "SLOW COMPUTER? Speed up your PC instantly: {url}",
                "FREE ANTIVIRUS: Protect your computer today: {url}",
                "DATA RECOVERY: Get back lost files. Call experts: {phone}",
            ],
            "dating": [
                "HOT SINGLES in your area waiting to meet you! Join free: {url}",
                "FIND LOVE: {age} year old {profession} seeking relationship: {url}",
                "DATING SUCCESS: Meet compatible partners today: {url}",
                "ROMANCE AWAITS: Your perfect match is online now: {url}",
                "SINGLE AND READY: Connect with local singles: {url}",
                "LOVE CONNECTION: Find your soulmate today: {url}",
                "DATING EXPERTS: Get dating advice and meet singles: {url}",
                "RELATIONSHIP HELP: Improve your love life: {url}",
            ],
            "urgent_calls": [
                "CALL NOW: Emergency {service} assistance needed. {phone}",
                "URGENT: Your {relative} needs help. Contact immediately: {phone}",
                "IMPORTANT: {company} calling about your account. Call back: {phone}",
                "TIME SENSITIVE: Act now or lose {benefit}. Call {phone}",
                "FINAL NOTICE: Last chance to claim your {prize}. Call {phone}",
                "CRITICAL: Your {service} subscription expires today. Call {phone}",
                "ACTION REQUIRED: Confirm your {benefit} immediately. {phone}",
                "DON'T MISS OUT: Limited time offer ends soon. Call {phone}",
            ],
        }

    def _get_random_placeholder(self, placeholder: str) -> str:
        """Generate random values for template placeholders."""
        if placeholder == "{bank}":
            return random.choice(
                [
                    "Bank of America",
                    "Chase",
                    "Wells Fargo",
                    "Citibank",
                    "PayPal",
                    "Capital One",
                ]
            )
        elif placeholder == "{card_type}":
            return random.choice(["Visa", "MasterCard", "American Express", "Discover"])
        elif placeholder == "{digits}":
            return "".join(random.choices(string.digits, k=4))
        elif placeholder == "{amount}":
            return str(random.randint(100, 10000))
        elif placeholder == "{lottery}":
            return random.choice(["Powerball", "Mega Millions", "Lotto", "Sweepstakes"])
        elif placeholder == "{percentage}":
            return str(random.randint(50, 500))
        elif placeholder == "{product}":
            return random.choice(
                [
                    "iPhone",
                    "laptop",
                    "TV",
                    "watch",
                    "shoes",
                    "clothes",
                    "supplements",
                    "software",
                ]
            )
        elif placeholder == "{discount}":
            return str(random.randint(20, 90))
        elif placeholder == "{code}":
            return "".join(random.choices(string.ascii_uppercase + string.digits, k=6))
        elif placeholder == "{hours}":
            return str(random.randint(1, 24))
        elif placeholder == "{price}":
            return str(random.randint(10, 500))
        elif placeholder == "{time}":
            return f"{random.randint(1,12)}:{random.randint(0,59):02d} PM"
        elif placeholder == "{rating}":
            return str(random.randint(4, 5))
        elif placeholder == "{service}":
            return random.choice(
                [
                    "Google",
                    "Facebook",
                    "Amazon",
                    "Netflix",
                    "iCloud",
                    "Microsoft",
                    "Apple",
                ]
            )
        elif placeholder == "{weight}":
            return str(random.randint(10, 50))
        elif placeholder == "{weeks}":
            return str(random.randint(1, 12))
        elif placeholder == "{condition}":
            return random.choice(
                [
                    "diabetes",
                    "arthritis",
                    "depression",
                    "anxiety",
                    "insomnia",
                    "headaches",
                ]
            )
        elif placeholder == "{years}":
            return str(random.randint(5, 20))
        elif placeholder == "{age}":
            return str(random.randint(25, 55))
        elif placeholder == "{profession}":
            return random.choice(
                [
                    "doctor",
                    "lawyer",
                    "engineer",
                    "teacher",
                    "artist",
                    "chef",
                    "photographer",
                ]
            )
        elif placeholder == "{relative}":
            return random.choice(
                ["mother", "father", "grandmother", "grandfather", "sister", "brother"]
            )
        elif placeholder == "{company}":
            return random.choice(
                ["IRS", "Microsoft", "Apple", "Amazon", "Google", "Facebook"]
            )
        elif placeholder == "{benefit}":
            return random.choice(
                ["prize", "refund", "bonus", "reward", "gift", "discount"]
            )
        elif placeholder == "{prize}":
            return random.choice(
                ["$1,000,000", "free vacation", "new car", "cash prize"]
            )
        elif placeholder == "{phone}":
            area = "".join(random.choices(string.digits, k=3))
            prefix = "".join(random.choices(string.digits, k=3))
            number = "".join(random.choices(string.digits, k=4))
            return f"1-{area}-{prefix}-{number}"
        elif placeholder == "{url}":
            domains = [
                "bit.ly",
                "tinyurl.com",
                "goo.gl",
                "spam-link.com",
                "fake-site.net",
                "phish-domain.org",
            ]
            path = "".join(
                random.choices(
                    string.ascii_lowercase + string.digits, k=random.randint(3, 8)
                )
            )
            return f"http://{random.choice(domains)}/{path}"
        else:
            return placeholder

    def _fill_template(self, template: str) -> str:
        """Fill template with random placeholder values."""
        result = template
        while "{" in result and "}" in result:
            start = result.find("{")
            end = result.find("}", start)
            if end == -1:
                break
            placeholder = result[start : end + 1]
            replacement = self._get_random_placeholder(placeholder)
            result = result.replace(placeholder, replacement, 1)
        return result

    def _add_variations(self, message: str) -> str:
        """Add realistic variations to make spam more diverse."""
        variations = []

        # Add urgency markers
        if random.random() > 0.6:
            variations.append(
                random.choice(
                    [
                        "URGENT!",
                        "IMPORTANT!",
                        "ACTION REQUIRED!",
                        "TIME SENSITIVE!",
                        "DON'T WAIT!",
                        "ACT NOW!",
                        "LIMITED TIME!",
                        "BREAKING!",
                    ]
                )
            )

        # Add personalization attempts
        if random.random() > 0.7:
            variations.append(
                random.choice(
                    [
                        "Dear Customer,",
                        "Hello User,",
                        "Hi There,",
                        "Attention:",
                        "Important Notice:",
                        "Security Alert:",
                        "Account Update:",
                    ]
                )
            )

        # Add call-to-action emphasis
        if random.random() > 0.5:
            variations.append(
                random.choice(
                    [
                        "Click here immediately!",
                        "Respond now!",
                        "Take action today!",
                        "Don't miss out!",
                        "Claim your prize!",
                        "Secure your account!",
                        "Update now!",
                        "Verify today!",
                    ]
                )
            )

        # Add disclaimers (ironically)
        if random.random() > 0.8:
            variations.append(
                random.choice(
                    [
                        "No purchase necessary.",
                        "Void where prohibited.",
                        "Terms and conditions apply.",
                        "Offer may expire.",
                        "Limited availability.",
                        "While supplies last.",
                    ]
                )
            )

        # Combine variations
        if variations:
            prefix = " ".join(variations[: random.randint(1, 2)])
            message = f"{prefix} {message}"

        # Add random capitalization for emphasis
        if random.random() > 0.7:
            words = message.split()
            for i in range(len(words)):
                if random.random() > 0.8:
                    words[i] = words[i].upper()
            message = " ".join(words)

        # Add extra punctuation
        if random.random() > 0.6:
            message += random.choice(["!!!", "!!", "!", "...", "!!!"])

        return message.strip()

    def generate_spam_message(self, category: str = None) -> Dict[str, Any]:
        """Generate a single synthetic spam message."""
        if category is None:
            category = random.choice(list(self.templates.keys()))

        template = random.choice(self.templates[category])
        message = self._fill_template(template)
        message = self._add_variations(message)

        return {
            "text": message,
            "label": "spam",
            "category": category,
            "source": "synthetic",
        }

    def generate_dataset(
        self, n_samples: int = 1000, balanced: bool = True
    ) -> List[Dict[str, Any]]:
        """Generate a dataset of synthetic spam messages."""
        spam_messages = []

        if balanced:
            # Generate equal samples from each category
            categories = list(self.templates.keys())
            samples_per_category = n_samples // len(categories)

            for category in categories:
                for _ in range(samples_per_category):
                    spam_messages.append(self.generate_spam_message(category))

            # Add remaining samples randomly
            remaining = n_samples % len(categories)
            for _ in range(remaining):
                spam_messages.append(self.generate_spam_message())
        else:
            # Generate randomly across all categories
            for _ in range(n_samples):
                spam_messages.append(self.generate_spam_message())

        # Shuffle to mix categories
        random.shuffle(spam_messages)
        return spam_messages

    def save_dataset(self, messages: List[Dict[str, Any]], filename: str):
        """Save synthetic spam dataset to JSONL file."""
        with open(filename, "w", encoding="utf-8") as f:
            for message in messages:
                f.write(json.dumps(message, ensure_ascii=False) + "\n")
        print(f"Saved {len(messages)} synthetic spam messages to {filename}")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate diverse synthetic spam messages"
    )
    parser.add_argument(
        "--output",
        default="data/synthetic/diverse_spam_messages.jsonl",
        help="Output file for synthetic spam",
    )
    parser.add_argument(
        "--count", type=int, default=2000, help="Number of spam messages to generate"
    )
    parser.add_argument(
        "--balanced",
        action="store_true",
        default=True,
        help="Generate balanced samples across spam categories",
    )

    args = parser.parse_args()

    generator = SpamGenerator()
    spam_dataset = generator.generate_dataset(args.count, args.balanced)
    generator.save_dataset(spam_dataset, args.output)

    # Print sample messages
    print("\nSample generated spam messages:")
    for i, msg in enumerate(random.sample(spam_dataset, min(5, len(spam_dataset)))):
        print(f"{i+1}. [{msg['category']}] {msg['text'][:100]}...")


if __name__ == "__main__":
    main()
