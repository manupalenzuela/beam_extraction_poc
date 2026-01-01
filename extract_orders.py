#!/usr/bin/env python3
"""
Order Extraction Testing System
================================
Extracts structured order data from German purchase order PDFs using OpenRouter.
Sends PDFs directly to AI models (GPT-4o, Claude, Gemini, etc.).
Tests extraction accuracy against expected outputs from dataset.csv.

Usage:
    python extract_orders.py
"""

import os
import re
import csv
import json
import base64
from pathlib import Path
from typing import Optional

from openai import OpenAI
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ============================================================================
# CONFIGURATION
# ============================================================================

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL = os.getenv("MODEL", "openai/gpt-4o")  # Default to GPT-4o

# Paths
PROJECT_DIR = Path(__file__).parent
DATASET_PATH = PROJECT_DIR / "dataset.csv"
INVOICES_DIR = PROJECT_DIR / "invoices"
RESULTS_DIR = PROJECT_DIR / "results"

# ============================================================================
# DATA MODELS (Pydantic)
# ============================================================================

class Product(BaseModel):
    position: int
    article_code: str
    quantity: int


class OrderExtraction(BaseModel):
    buyer_company_name: Optional[str] = None
    buyer_person_name: Optional[str] = None
    buyer_email_address: Optional[str] = None
    order_number: Optional[str] = None
    order_date: Optional[str] = None
    delivery_address_street: Optional[str] = None
    delivery_address_city: Optional[str] = None
    delivery_address_postal_code: Optional[str] = None
    products: list[Product] = Field(default_factory=list)


# ============================================================================
# EXTRACTION PROMPT (Generic - works for any German purchase order PDF)
# ============================================================================

EXTRACTION_PROMPT_TEMPLATE = """You are extracting order data from German purchase orders (Bestellungen). You have TWO sources that COMPLEMENT each other: an EMAIL and the attached PDF.

## SOURCE A: EMAIL
```
{email_text}
```

## SOURCE B: PDF (attached)

---

## EXTRACTION RULES

### RULE 1: BUYER IDENTIFICATION (Critical!)
The BUYER is the company PLACING the order, NOT the recipient.

**KEY CHECK: The EMAIL sender's domain should match the BUYER company!**

BUYER indicators (EXTRACT these):
- Company whose domain MATCHES the email sender's domain
- Company name in LETTERHEAD/HEADER at TOP of PDF (often with logo, may be in colored text)
- Company in "Versandanschrift:" section that matches email domain

SELLER indicators (IGNORE these):
- Address block after "An:", "Firma:", "Lieferant:" - this is the ORDER RECIPIENT
- Company that does NOT match the email sender's domain
- If a company in the footer doesn't match the email domain, it may be a third-party (ignore it)

### RULE 2: PERSON NAME
Look for labels: "Kontakt:", "Sachbearbeiter:", "Ansprechpartner:", "Besteller:", "unser Zeichen:", "Ihr Ansprechpartner:"
- If format is "Last First" -> reverse to "First Last"
- If abbreviated in PDF (e.g., "M. Schmidt", "Schmidt M.") -> get full name from EMAIL signature

### RULE 3: EMAIL ADDRESS
Apply these rules IN ORDER:

1. If PDF email has DIFFERENT DOMAIN than email "Von:" domain -> use PDF email
2. If EMAIL SIGNATURE has a PERSONAL email (firstname.lastname@ or firstname@) -> use signature email
3. If both sources have GENERIC email (info@, einkauf@, produktion@, bestellung@) -> use that generic email

### RULE 4: DELIVERY ADDRESS
Search for these labels IN ORDER of priority:
1. "Lieferadresse:" or "Lieferanschrift:"
2. "Bitte liefern Sie an:"
3. "Versandanschrift:" - if multiple addresses, use the BUYER's address (matching email domain)
4. If no explicit delivery section -> use BUYER's address from letterhead or email signature
5. Address with "WERK" designation

### RULE 5: ORDER NUMBER
- Remove letter-only prefixes: "BT 12345" -> "12345"
- If contains "/", take the SECOND part: "77011/241494" -> "241494"
- KEEP year prefixes: "2024-08477" stays as "2024-08477"

### RULE 6: ARTICLE CODE
The article_code is the SELLER's product reference (what the seller calls this product).

Look for these patterns IN ORDER of priority:
1. "Ihre Materialnummer:" or "Ihre Mat.-Nr:" -> use this code
2. "Artikel-Nr.", "Art.-Nr.", "Art-Nr:" column
3. "Bestellnummer:" within product row
4. If TWO codes appear together -> take the SECOND one (first is usually buyer's internal code)
5. Code on separate line below product description

### RULE 7: PRODUCTS
- Extract ALL line items from PDF order table
- Skip discount/service lines ("Rabatt", "Skonto", "Tagesaktion", negative amounts)
- Normalize position: "001" -> 1, "1,0" -> 1
- Normalize quantity: "3,00 Stk" -> 3, remove units (Stk, Stück, pcs)

### RULE 8: DATES
Normalize to DD.MM.YYYY format:
- "29.Oct.2024" -> "29.10.2024"
- "14. November 2024" -> "14.11.2024"
- "2024-11-14" -> "14.11.2024"

---

## OUTPUT FORMAT

Return ONLY valid JSON (no markdown, no explanation):
{{
  "buyer_company_name": "string or null",
  "buyer_person_name": "string or null",
  "buyer_email_address": "string or null",
  "order_number": "string or null",
  "order_date": "DD.MM.YYYY or null",
  "delivery_address_street": "string or null",
  "delivery_address_city": "string or null",
  "delivery_address_postal_code": "string or null",
  "products": [{{"position": 1, "article_code": "string", "quantity": 1}}]
}}

## VALIDATION
Before returning, verify:
- buyer_company = matches email sender domain, NOT the "An:" recipient
- buyer_person = full name in "First Last" format
- order_number = normalized (no letter prefix, second part if "/" present)
- article_code = seller's code (second code if two shown, or from "Ihre Materialnummer")
- All products extracted from table
- No hallucination - use null if not found"""


# ============================================================================
# PDF EXTRACTION VIA OPENROUTER
# ============================================================================

def extract_from_pdf(pdf_path: Path, email_text: str, client: OpenAI) -> dict:
    """Send PDF + email to OpenRouter and extract order data."""

    # Build prompt with email text embedded
    prompt = EXTRACTION_PROMPT_TEMPLATE.format(email_text=email_text)

    # Read PDF file as base64
    with open(pdf_path, "rb") as f:
        pdf_base64 = base64.b64encode(f.read()).decode("utf-8")

    # Send to OpenRouter with PDF
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "file",
                    "file": {
                        "filename": pdf_path.name,
                        "file_data": f"data:application/pdf;base64,{pdf_base64}"
                    }
                }
            ]
        }],
        temperature=0.1,
        max_tokens=4096
    )

    # Parse JSON response
    response_text = response.choices[0].message.content.strip()

    # Clean up response (remove markdown code blocks if present)
    if response_text.startswith("```"):
        response_text = re.sub(r"^```(?:json)?\n?", "", response_text)
        response_text = re.sub(r"\n?```$", "", response_text)

    try:
        return json.loads(response_text)
    except json.JSONDecodeError as e:
        print(f"  [WARNING] Failed to parse JSON: {e}")
        print(f"  Response: {response_text[:500]}...")
        return {}


# ============================================================================
# EXPECTED OUTPUT PARSER
# ============================================================================

def parse_expected_output(expected_text: str) -> dict:
    """Parse the bullet-point expected output format from dataset.csv."""
    result = {
        "buyer_company_name": None,
        "buyer_person_name": None,
        "buyer_email_address": None,
        "order_number": None,
        "order_date": None,
        "delivery_address_street": None,
        "delivery_address_city": None,
        "delivery_address_postal_code": None,
        "products": []
    }

    current_product = {}
    lines = expected_text.strip().split("\n")

    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue

        # Check for field patterns like "• field_name: value" or "field_name: value"
        # Use (.*) instead of (.+) to allow empty values after colon
        match = re.match(r"[•\-]?\s*(\w+):\s*(.*)", line)
        if match:
            field_name = match.group(1).strip()
            value = match.group(2).strip()

            # Map to our schema
            if field_name == "buyer_company_name":
                result["buyer_company_name"] = value if value else None
            elif field_name == "buyer_person_name":
                result["buyer_person_name"] = value if value else None
            elif field_name == "buyer_email_address":
                # Email might be on next line if value is empty
                if not value:
                    if i + 1 < len(lines):
                        next_line = lines[i + 1].strip()
                        if "@" in next_line and not re.match(r"[•\-]?\s*\w+:", next_line):
                            result["buyer_email_address"] = next_line
                else:
                    result["buyer_email_address"] = value
            elif field_name == "order_number":
                result["order_number"] = value if value else None
            elif field_name == "order_date":
                result["order_date"] = value if value else None
            elif field_name == "delivery_address_street":
                result["delivery_address_street"] = value if value else None
            elif field_name == "delivery_address_city":
                result["delivery_address_city"] = value if value else None
            elif field_name == "delivery_address_postal_code":
                result["delivery_address_postal_code"] = value if value else None
            elif field_name == "position":
                # Start new product or add to current
                if current_product and "position" in current_product:
                    result["products"].append(current_product.copy())
                current_product = {"position": int(value)}
            elif field_name == "article_code":
                current_product["article_code"] = value
            elif field_name == "quantity":
                current_product["quantity"] = int(value)

    # Don't forget last product
    if current_product and "position" in current_product:
        result["products"].append(current_product)

    return result


# ============================================================================
# COMPARISON ENGINE
# ============================================================================

def normalize_string(s: str) -> str:
    """Normalize string for comparison."""
    if s is None:
        return ""
    s = str(s).lower().strip()
    # Normalize German umlauts both ways (ü -> u AND ue -> u)
    s = s.replace("ß", "ss")
    s = s.replace("ä", "a").replace("ae", "a")
    s = s.replace("ö", "o").replace("oe", "o")
    s = s.replace("ü", "u").replace("ue", "u")
    # Normalize street abbreviations
    s = s.replace("straße", "str").replace("strasse", "str").replace("str.", "str")
    # Normalize company name variants
    s = s.replace("gmbh & co. kg", "gmbh co kg").replace("gmbh & co.kg", "gmbh co kg")
    s = s.replace(" & ", " and ").replace("&", " and ")  # Normalize & to and
    s = " ".join(s.split())
    return s


def normalize_email(email: str) -> str:
    """Normalize email for comparison."""
    if email is None:
        return ""
    return str(email).lower().strip()


def compare_values(extracted, expected, field_name: str) -> dict:
    """Compare extracted vs expected value."""
    if extracted is None and expected is None:
        return {"match": True, "type": "both_null", "score": 1.0}

    if extracted is None:
        return {"match": False, "type": "missing", "score": 0.0}

    if expected is None:
        return {"match": False, "type": "extra", "score": 0.5}

    ext_str = str(extracted)
    exp_str = str(expected)

    if ext_str == exp_str:
        return {"match": True, "type": "exact", "score": 1.0}

    if "email" in field_name:
        ext_norm = normalize_email(ext_str)
        exp_norm = normalize_email(exp_str)
    else:
        ext_norm = normalize_string(ext_str)
        exp_norm = normalize_string(exp_str)

    if ext_norm == exp_norm:
        return {"match": True, "type": "normalized", "score": 0.95}

    if ext_norm in exp_norm or exp_norm in ext_norm:
        return {"match": False, "type": "partial", "score": 0.7}

    return {"match": False, "type": "mismatch", "score": 0.0}


def compare_products(extracted_products: list, expected_products: list) -> list[dict]:
    """Compare product lists."""
    results = []

    extracted_by_pos = {p.get("position"): p for p in extracted_products}
    expected_by_pos = {p.get("position"): p for p in expected_products}

    all_positions = set(extracted_by_pos.keys()) | set(expected_by_pos.keys())

    for pos in sorted(all_positions):
        ext = extracted_by_pos.get(pos, {})
        exp = expected_by_pos.get(pos, {})

        if not exp:
            results.append({
                "position": pos, "field": "product",
                "extracted": ext, "expected": None,
                "match": False, "type": "extra_product"
            })
            continue

        if not ext:
            results.append({
                "position": pos, "field": "product",
                "extracted": None, "expected": exp,
                "match": False, "type": "missing_product"
            })
            continue

        # Compare article_code
        ext_code = ext.get("article_code")
        exp_code = exp.get("article_code")
        code_result = compare_values(ext_code, exp_code, "article_code")
        results.append({"position": pos, "field": "article_code",
                       "extracted": ext_code, "expected": exp_code, **code_result})

        # Compare quantity
        ext_qty = ext.get("quantity")
        exp_qty = exp.get("quantity")
        qty_result = compare_values(ext_qty, exp_qty, "quantity")
        results.append({"position": pos, "field": "quantity",
                       "extracted": ext_qty, "expected": exp_qty, **qty_result})

    return results


def compare_extraction(extracted: dict, expected: dict) -> list[dict]:
    """Compare full extraction against expected output."""
    results = []

    scalar_fields = [
        "buyer_company_name", "buyer_person_name", "buyer_email_address",
        "order_number", "order_date",
        "delivery_address_street", "delivery_address_city", "delivery_address_postal_code"
    ]

    for field in scalar_fields:
        ext_val = extracted.get(field)
        exp_val = expected.get(field)
        result = compare_values(ext_val, exp_val, field)
        results.append({"field": field, "extracted": ext_val, "expected": exp_val, **result})

    ext_products = extracted.get("products", [])
    exp_products = expected.get("products", [])
    product_results = compare_products(ext_products, exp_products)
    results.extend(product_results)

    return results


# ============================================================================
# REPORTING
# ============================================================================

def print_comparison_result(order_name: str, results: list[dict]):
    """Print colored comparison results for an order."""
    total = len(results)
    matches = sum(1 for r in results if r.get("match", False))
    accuracy = (matches / total * 100) if total > 0 else 0

    GREEN = "\033[92m"
    RED = "\033[91m"
    YELLOW = "\033[93m"
    RESET = "\033[0m"
    BOLD = "\033[1m"

    if accuracy >= 90:
        status_color = GREEN
    elif accuracy >= 70:
        status_color = YELLOW
    else:
        status_color = RED

    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}{order_name}{RESET}")
    print(f"Accuracy: {status_color}{accuracy:.1f}%{RESET} ({matches}/{total} fields)")
    print(f"{'='*60}")

    for r in results:
        field = r.get("field", "")
        position = r.get("position", "")
        if position:
            field = f"product[{position}].{field}"

        match = r.get("match", False)

        if match:
            status = f"{GREEN}✓{RESET}"
        else:
            status = f"{RED}✗{RESET}"

        extracted = r.get("extracted", "")
        expected = r.get("expected", "")

        if not match:
            print(f"  {status} {field}")
            print(f"      Expected: {expected}")
            print(f"      Got:      {extracted}")

    return accuracy


def save_results_csv(all_results: list[dict], output_path: Path):
    """Save detailed results to CSV."""
    output_path.parent.mkdir(exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "order", "field", "position", "extracted", "expected",
            "match", "match_type", "score"
        ])
        writer.writeheader()

        for order_result in all_results:
            order_name = order_result["order"]
            for r in order_result["comparisons"]:
                writer.writerow({
                    "order": order_name,
                    "field": r.get("field", ""),
                    "position": r.get("position", ""),
                    "extracted": r.get("extracted", ""),
                    "expected": r.get("expected", ""),
                    "match": r.get("match", False),
                    "match_type": r.get("type", ""),
                    "score": r.get("score", 0.0)
                })


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Run extraction tests on all orders in dataset."""

    print("\n" + "="*60)
    print("ORDER EXTRACTION TESTING SYSTEM")
    print("Using OpenRouter.ai")
    print("="*60)

    # Validate API key
    if not OPENROUTER_API_KEY:
        print("\n[ERROR] OPENROUTER_API_KEY not found!")
        print("Please set it in your .env file:")
        print("  OPENROUTER_API_KEY=your_key_here")
        print("  MODEL=openai/gpt-4o")
        return

    # Initialize OpenRouter client
    client = OpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1"
    )
    print(f"\nUsing model: {MODEL}")

    # Load dataset
    if not DATASET_PATH.exists():
        print(f"\n[ERROR] Dataset not found: {DATASET_PATH}")
        return

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        test_cases = list(reader)

    print(f"Loaded {len(test_cases)} test cases from dataset.csv")

    # Process each order
    all_results = []
    accuracies = []

    for i, case in enumerate(test_cases, 1):
        order_name = case["Sales Receipt"]
        email_text = case["Sales Email"]  # Get email from CSV
        expected_output = case["Expected Output"]

        print(f"\n[{i}/{len(test_cases)}] Processing: {order_name}")

        # Find PDF file
        pdf_path = INVOICES_DIR / order_name
        if not pdf_path.exists():
            print(f"  [ERROR] PDF not found: {pdf_path}")
            continue

        # Extract from PDF + Email
        print(f"  Sending PDF + Email to {MODEL}...")
        try:
            extracted = extract_from_pdf(pdf_path, email_text, client)
        except Exception as e:
            print(f"  [ERROR] Extraction failed: {e}")
            continue

        # Parse expected output
        expected = parse_expected_output(expected_output)

        # Compare results
        comparisons = compare_extraction(extracted, expected)

        # Print results
        accuracy = print_comparison_result(order_name, comparisons)
        accuracies.append(accuracy)

        all_results.append({
            "order": order_name,
            "extracted": extracted,
            "expected": expected,
            "comparisons": comparisons,
            "accuracy": accuracy
        })

    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)

    if accuracies:
        avg_accuracy = sum(accuracies) / len(accuracies)
        print(f"\nTotal orders tested: {len(accuracies)}")
        print(f"Average accuracy: {avg_accuracy:.1f}%")
        print(f"Best: {max(accuracies):.1f}%")
        print(f"Worst: {min(accuracies):.1f}%")

    # Save results
    results_path = RESULTS_DIR / "extraction_results.csv"
    save_results_csv(all_results, results_path)
    print(f"\nDetailed results saved to: {results_path}")


if __name__ == "__main__":
    main()
