"""
Market reference price matching, baseline calculation, and CSV import helpers.

Grounds price predictions in verified comparable product listings stored in
the local MarketPriceReference table so the LLM never invents arbitrary prices.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from statistics import median
from typing import Iterable

from .models import MarketPriceReference

STOP_WORDS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "your",
    "this",
    "that",
    "edition",
    "series",
    "india",
    "indian",
    "new",
    "original",
    "official",
    "best",
    "premium",
    "inch",
    "inches",
    "pack",
    "color",
    "colour",
    "black",
    "white",
    "blue",
    "green",
    "red",
    "silver",
    "gold",
    "grey",
    "gray",
    "brown",
    "pink",
    "starlight",
    "midnight",
}

ACCESSORY_KEYWORDS = {
    "case",
    "cover",
    "backcover",
    "bumper",
    "tempered",
    "screen protector",
    "screenguard",
    "charger",
    "adapter",
    "cable",
    "pouch",
    "sleeve",
    "skin",
    "strap",
    "earpad",
    "earpads",
    "earcushion",
    "replacement",
    "stand",
    "mount",
    "holder",
    "dock",
    "stylus",
    "keychain",
    "bag",
    "backpack",
}

# Product subtype detection prevents cross-type matches inside broad categories
# such as "Electronics" (e.g., never match headphones to a smartphone or laptop).
SUBTYPE_KEYWORDS: dict[str, set[str]] = {
    "smartphone": {
        "iphone",
        "smartphone",
        "galaxy",
        "pixel",
        "oneplus",
        "redmi",
        "realme",
        "poco",
        "vivo",
        "oppo",
        "iqoo",
        "motorola",
        "moto",
        "phone",
        "mobile",
        "android",
        "5g",
    },
    "laptop": {
        "laptop",
        "notebook",
        "macbook",
        "inspiron",
        "pavilion",
        "ideapad",
        "thinkpad",
        "vivobook",
        "zenbook",
        "chromebook",
        "ultrabook",
        "latitude",
        "vostro",
        "xps",
    },
    "headphones": {
        "headphone",
        "headphones",
        "headset",
        "rockerz",
        "earphone",
        "earphones",
        "earbud",
        "earbuds",
        "airpods",
        "neckband",
        "tws",
        "audio",
        "over-ear",
        "on-ear",
    },
    "speaker": {"speaker", "speakers", "soundbar", "bluetooth speaker", "woofer"},
    "smartwatch": {"smartwatch", "smart watch", "fitness band", "band", "apple watch"},
    "wristwatch": {
        "wristwatch",
        "wrist watch",
        "watch",
        "analog",
        "chronograph",
        "enticer",
        "mtp",
        "edifice",
        "g-shock",
        "quartz",
    },
    "chair": {"chair", "chairs", "office chair", "study chair", "armchair", "recliner"},
    "table": {"table", "desk", "workstation", "coffee table", "study table"},
    "footwear": {"shoe", "shoes", "sneaker", "sneakers", "sandal", "boot", "boots"},
    "apparel": {"shirt", "t-shirt", "tshirt", "kurta", "jeans", "jacket", "dress", "saree"},
    "appliance": {"fridge", "refrigerator", "washer", "washing machine", "microwave", "mixer", "grinder", "blender", "ac", "television", "tv"},
}

SPEC_PATTERNS = [
    r"\b\d+\s?(?:gb|tb|mb)\b",
    r"\bi[3579]\b",
    r"\bryzen\s?[3579]\b",
    r"\bm[1-4]\b",
    r"\b(?:1[0-4]|9)th\s?gen\b",
    r"\b(?:pro|max|ultra|plus|mini|lite|fe|neo|se)\b",
]

REQUIRED_CSV_COLUMNS = {"product_name", "category", "price"}
VALID_CONDITIONS = {"new", "refurbished", "used"}


@dataclass
class ComparableMatch:
    reference: MarketPriceReference
    score: int
    reasons: list[str]


@dataclass
class PricingBaseline:
    matches: list[ComparableMatch]
    median_price: Decimal
    min_price: Decimal
    max_price: Decimal
    allowed_min: Decimal
    allowed_max: Decimal
    confidence: str  # "high" | "medium" | "low"
    detected_subtype: str | None


def _normalize_text(text: str) -> str:
    cleaned = (text or "").lower()
    cleaned = re.sub(r"[^a-z0-9\s\-]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _tokenize(text: str) -> set[str]:
    norm = _normalize_text(text)
    raw = re.findall(r"[a-z0-9]+", norm)
    return {tok for tok in raw if tok not in STOP_WORDS and (len(tok) > 1 or tok.isdigit())}


def _is_accessory(text: str) -> bool:
    norm = _normalize_text(text)
    tokens = _tokenize(norm)
    for kw in ACCESSORY_KEYWORDS:
        if " " in kw:
            if kw in norm:
                return True
        elif kw in tokens:
            return True
    return False


def detect_product_subtype(product_name: str, category: str = "", description: str = "") -> str | None:
    """Detect a specific product subtype so unrelated items aren't compared."""
    # Prioritize product_name and category strongly over marketing description copy.
    primary_norm = _normalize_text(f"{product_name} {category}")
    primary_tokens = set(re.findall(r"[a-z0-9]+", primary_norm))

    # Check smartwatch before wristwatch so "smart watch" never matches "watch".
    priority_order = [
        "smartphone",
        "laptop",
        "headphones",
        "speaker",
        "smartwatch",
        "wristwatch",
        "chair",
        "table",
        "footwear",
        "apparel",
        "appliance",
    ]
    for subtype in priority_order:
        keywords = SUBTYPE_KEYWORDS[subtype]
        for kw in keywords:
            if " " in kw or "-" in kw:
                if kw in primary_norm:
                    return subtype
            elif kw in primary_tokens:
                return subtype

    if description:
        desc_norm = _normalize_text(description)
        desc_tokens = set(re.findall(r"[a-z0-9]+", desc_norm))
        for subtype in priority_order:
            keywords = SUBTYPE_KEYWORDS[subtype]
            for kw in keywords:
                if " " in kw or "-" in kw:
                    if kw in desc_norm:
                        return subtype
                elif kw in desc_tokens:
                    return subtype
    return None


def _extract_specs(text: str) -> set[str]:
    norm = _normalize_text(text)
    found: set[str] = set()
    for pattern in SPEC_PATTERNS:
        for match in re.findall(pattern, norm):
            found.add(re.sub(r"\s+", "", match))
    return found


def _extract_storage_values(specs: set[str]) -> set[str]:
    return {s for s in specs if re.fullmatch(r"\d+(?:gb|tb)", s)}


def _extract_tier_variants(specs: set[str]) -> set[str]:
    return {s for s in specs if s in {"pro", "max", "ultra", "plus", "mini", "lite", "fe", "neo", "se"}}


def _extract_processor_tiers(specs: set[str]) -> set[str]:
    return {
        spec
        for spec in specs
        if re.fullmatch(r"(?:i[3579]|ryzen[3579]|m[1-4])", spec)
    }


def _extract_model_numbers(text: str) -> set[str]:
    return set(re.findall(r"\b(?:[a-z]+\d+|\d+[a-z]+|\d{2,4})\b", _normalize_text(text)))


def find_comparable_references(
    product_name: str,
    category: str,
    description: str = "",
    condition: str = "new",
    brand: str = "",
    model_name: str = "",
    specifications: str = "",
    references: Iterable[MarketPriceReference] | None = None,
    max_results: int = 8,
) -> list[ComparableMatch]:
    """
    Rank comparable MarketPriceReference records by brand, model, subtype,
    specifications, category, and condition relevance.
    """
    target_identity = _normalize_text(f"{product_name} {brand} {model_name}")
    target_cat_tokens = _tokenize(category)
    target_name_tokens = _tokenize(target_identity)
    target_spec_text = f"{product_name} {model_name} {specifications} {description}"
    target_specs = _extract_specs(target_spec_text)
    target_storage = _extract_storage_values(target_specs)
    target_tiers = _extract_tier_variants(target_specs)
    target_processors = _extract_processor_tiers(target_specs)
    target_models = _extract_model_numbers(f"{product_name} {model_name}")
    target_is_accessory = _is_accessory(product_name)
    target_subtype = detect_product_subtype(product_name, category, description)
    target_condition = (condition or "new").strip().lower()
    if target_condition not in VALID_CONDITIONS:
        target_condition = "new"

    candidates = (
        list(references)
        if references is not None
        else list(MarketPriceReference.objects.all())
    )
    target_brand = _normalize_text(brand)
    if not target_brand:
        target_brand = next(
            (
                _normalize_text(ref.brand)
                for ref in candidates
                if ref.brand
                and re.search(
                    rf"\b{re.escape(_normalize_text(ref.brand))}\b",
                    target_identity,
                )
            ),
            "",
        )

    scored: list[ComparableMatch] = []
    for ref in candidates:
        if not ref.source_note.strip():
            continue
        ref_is_accessory = _is_accessory(ref.product_name)
        if target_is_accessory != ref_is_accessory:
            continue

        ref_brand_norm = _normalize_text(ref.brand)
        if target_brand and ref_brand_norm and target_brand != ref_brand_norm:
            continue

        if ref.condition != target_condition:
            continue

        ref_subtype = detect_product_subtype(ref.product_name, ref.category, ref.specifications)
        if target_subtype and ref_subtype and target_subtype != ref_subtype:
            continue

        score = 0
        reasons: list[str] = []

        ref_name_norm = _normalize_text(ref.product_name)
        ref_model_norm = _normalize_text(ref.model_name)
        ref_cat_tokens = _tokenize(ref.category)
        ref_name_tokens = _tokenize(f"{ref.product_name} {ref.brand} {ref.model_name}")
        ref_specs = _extract_specs(f"{ref.product_name} {ref.model_name} {ref.specifications}")
        ref_storage = _extract_storage_values(ref_specs)
        ref_tiers = _extract_tier_variants(ref_specs)
        ref_processors = _extract_processor_tiers(ref_specs)
        ref_models = _extract_model_numbers(f"{ref.product_name} {ref.model_name}")

        # 1. Brand match
        brand_matched = False
        if ref_brand_norm and target_brand == ref_brand_norm:
            score += 32
            brand_matched = True
            reasons.append(f"brand:{ref.brand}")

        # 2. Subtype match
        subtype_matched = False
        if target_subtype and ref_subtype and target_subtype == ref_subtype:
            score += 18
            subtype_matched = True
            reasons.append(f"subtype:{ref_subtype}")

        # 3. Exact model phrase match
        model_matched = False
        if ref_model_norm and len(ref_model_norm) >= 2 and re.search(
            rf"\b{re.escape(ref_model_norm)}\b", target_identity
        ):
            score += 45
            model_matched = True
            reasons.append(f"model:{ref.model_name}")
        elif ref_name_norm and ref_name_norm == target_identity:
            score += 40
            model_matched = True
            reasons.append("exact_name")
        else:
            common_models = target_models & ref_models
            if common_models:
                # Require brand or subtype agreement when matching short numbers like "15"
                if brand_matched or subtype_matched or any(len(m) >= 3 for m in common_models):
                    score += min(30, 18 * len(common_models))
                    model_matched = True
                    reasons.append(f"model_num:{','.join(sorted(common_models))}")

        # 4. General product-name token overlap
        common_tokens = target_name_tokens & ref_name_tokens
        if common_tokens:
            score += min(24, 7 * len(common_tokens))

        # 5. Category match
        if target_cat_tokens and ref_cat_tokens and (target_cat_tokens & ref_cat_tokens):
            score += 10
            reasons.append("category")

        # 6. Specification & variant alignment (storage, CPU, tier)
        if target_specs and ref_specs:
            common_specs = target_specs & ref_specs
            if common_specs:
                score += min(24, 12 * len(common_specs))
                reasons.append(f"specs:{','.join(sorted(common_specs))}")

        if target_storage and ref_storage and not target_storage.issubset(ref_storage):
            continue

        if target_tiers != ref_tiers and (target_tiers or ref_tiers):
            continue

        if target_processors and ref_processors and target_processors != ref_processors:
            continue

        # 7. Condition match
        score += 10
        reasons.append(f"condition:{ref.condition}")

        # Reject weak or coincidental matches (e.g. only category "Electronics" matched)
        is_meaningful = brand_matched or model_matched or (subtype_matched and len(common_tokens) >= 1)
        if not is_meaningful or score < 30:
            continue

        scored.append(ComparableMatch(reference=ref, score=score, reasons=reasons))

    scored.sort(key=lambda item: (item.score, item.reference.updated_at), reverse=True)
    if not scored:
        return []

    top_score = scored[0].score
    # When we have exact brand+model matches, narrow comparables to that tier
    # so budget/unrelated items in the same category don't skew the median.
    if top_score >= 95:
        filtered = [m for m in scored if m.score >= max(65, top_score - 28)]
    elif top_score >= 65:
        filtered = [m for m in scored if m.score >= max(45, top_score - 28)]
    else:
        filtered = [m for m in scored if m.score >= max(30, top_score - 22)]

    return filtered[:max_results]


def _quantize_inr(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def get_pricing_baseline(
    product_name: str,
    category: str,
    description: str = "",
    condition: str = "new",
    brand: str = "",
    model_name: str = "",
    specifications: str = "",
    references: Iterable[MarketPriceReference] | None = None,
) -> PricingBaseline | None:
    """
    Calculate a median-based INR pricing baseline and valid bounds from
    comparable market price references. Returns None when no reliable match exists.
    """
    matches = find_comparable_references(
        product_name=product_name,
        category=category,
        description=description,
        condition=condition,
        brand=brand,
        model_name=model_name,
        specifications=specifications,
        references=references,
    )
    if not matches:
        return None

    prices = [m.reference.price for m in matches]
    med = _quantize_inr(Decimal(str(median(prices))))
    min_p = _quantize_inr(min(prices))
    max_p = _quantize_inr(max(prices))

    # Derive reasonable validation bounds anchored tightly to the reference set
    spread_ratio = float(max_p / min_p) if min_p > 0 else 1.0
    if spread_ratio <= 1.8:
        allowed_min = max(min_p * Decimal("0.80"), med * Decimal("0.72"))
        allowed_max = min(max_p * Decimal("1.20"), med * Decimal("1.28"))
    else:
        allowed_min = max(min_p * Decimal("0.85"), med * Decimal("0.65"))
        allowed_max = min(max_p * Decimal("1.15"), med * Decimal("1.35"))

    # Absolute sanity safety clamp against median
    allowed_min = max(Decimal("0.01"), allowed_min, med * Decimal("0.50"))
    allowed_max = min(Decimal("9999999999.99"), allowed_max, med * Decimal("2.00"))
    if allowed_min > allowed_max:
        allowed_min = med * Decimal("0.85")
        allowed_max = med * Decimal("1.15")

    top_score = matches[0].score
    if len(matches) >= 3 and top_score >= 85:
        confidence = "high"
    elif len(matches) >= 2 and top_score >= 60:
        confidence = "medium"
    else:
        confidence = "low"

    return PricingBaseline(
        matches=matches,
        median_price=med,
        min_price=min_p,
        max_price=max_p,
        allowed_min=_quantize_inr(allowed_min),
        allowed_max=_quantize_inr(allowed_max),
        confidence=confidence,
        detected_subtype=detect_product_subtype(product_name, category, description),
    )


def import_reference_prices_from_csv(file_obj) -> tuple[int, int, list[str]]:
    """
    Import or update MarketPriceReference rows from an uploaded or open CSV file.

    Required columns: product_name, category, price
    Optional columns: brand, model_name, specifications, condition, source_note

    Returns:
        (created_count, updated_count, errors)
    """
    raw = file_obj.read()
    if isinstance(raw, bytes):
        text = raw.decode("utf-8-sig")
    else:
        text = raw

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        return 0, 0, ["The CSV file is empty or missing a header row."]

    headers = {h.strip().lower() for h in reader.fieldnames if h}
    missing = REQUIRED_CSV_COLUMNS - headers
    if missing:
        missing_str = ", ".join(sorted(missing))
        return 0, 0, [f"Missing required CSV column(s): {missing_str}"]

    created = 0
    updated = 0
    errors: list[str] = []

    for row_num, raw_row in enumerate(reader, start=2):
        row = {
            (k.strip().lower() if k else ""): (v.strip() if isinstance(v, str) else "")
            for k, v in raw_row.items()
        }
        name = row.get("product_name", "")
        category = row.get("category", "")
        raw_price = row.get("price", "")

        if not name or not category or not raw_price:
            errors.append(f"Row {row_num}: product_name, category, and price are required.")
            continue

        cleaned_price = re.sub(r"[₹,\s]", "", raw_price)
        cleaned_price = re.sub(r"(?i)(?:INR|RS\.?)", "", cleaned_price).strip()
        try:
            price = Decimal(cleaned_price)
            if not price.is_finite():
                raise InvalidOperation
            price = price.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        except InvalidOperation:
            errors.append(f"Row {row_num}: Invalid price '{raw_price}'.")
            continue

        if price <= Decimal("0.00") or price > Decimal("9999999999.99"):
            errors.append(f"Row {row_num}: Price must be positive and within the supported INR range.")
            continue

        condition = (row.get("condition") or "new").lower()
        if condition not in VALID_CONDITIONS:
            errors.append(
                f"Row {row_num}: Invalid condition '{condition}' (use new, refurbished, or used)."
            )
            continue

        brand = row.get("brand", "")
        model_name = row.get("model_name", "")
        specifications = row.get("specifications", "")
        source_note = row.get("source_note", "")
        if not source_note:
            errors.append(
                f"Row {row_num}: source_note is required to document the price source and verification date."
            )
            continue
        oversized_fields = [
            field
            for field, value, limit in (
                ("product_name", name, 200),
                ("brand", brand, 100),
                ("model_name", model_name, 120),
                ("category", category, 100),
                ("source_note", source_note, 500),
            )
            if len(value) > limit
        ]
        if oversized_fields:
            errors.append(
                f"Row {row_num}: value too long for {', '.join(oversized_fields)}."
            )
            continue

        _, was_created = MarketPriceReference.objects.update_or_create(
            product_name=name,
            brand=brand,
            model_name=model_name,
            category=category,
            specifications=specifications,
            condition=condition,
            source_note=source_note,
            defaults={
                "price": price,
            },
        )
        if was_created:
            created += 1
        else:
            updated += 1

    return created, updated, errors

