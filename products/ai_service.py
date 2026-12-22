"""
Ollama Local LLM integration service for AI-Powered Product Assistant.

Communicates with the local Ollama REST API (default: http://localhost:11434/api/generate)
using the Python `requests` library. No API key or external cloud service is required.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any
from urllib.parse import urlparse, urlunparse

import requests
from django.conf import settings

from .pricing import PricingBaseline, get_pricing_baseline

logger = logging.getLogger(__name__)

MAX_ALLOWED_PRICE = Decimal("9999999999.99")
MIN_DESCRIPTION_LENGTH = 15
CONFIDENCE_RANK = {"low": 1, "medium": 2, "high": 3}
PRICING_STRATEGIES = {
    "competitive": "Favor the lower part of the comparable range to compete on price.",
    "balanced": "Favor the median comparable price for a balanced market position.",
    "premium": "Favor the upper part of the comparable range only when the supplied specifications support it.",
}


class OllamaError(Exception):
    """Base exception for Ollama AI service failures."""


class OllamaConnectionError(OllamaError):
    """Raised when the Ollama server cannot be reached or times out."""


class OllamaResponseError(OllamaError):
    """Raised when Ollama returns an HTTP error or invalid/unusable content."""


class PriceUnavailableError(OllamaError):
    """Raised when no reliable market reference data is available for pricing."""


@dataclass
class PriceEstimate:
    suggested_price: Decimal
    currency: str
    confidence: str  # "high" | "medium" | "low"
    reason: str
    reference_count: int
    median_reference_price: Decimal
    min_reference_price: Decimal
    max_reference_price: Decimal


def _get_config() -> tuple[str, str, int]:
    """Read configurable Ollama settings from Django settings."""
    api_url = getattr(settings, "OLLAMA_API_URL", "http://localhost:11434/api/generate")
    model = getattr(settings, "OLLAMA_MODEL", "llama3.2:3b")
    timeout = int(getattr(settings, "OLLAMA_TIMEOUT", 120))
    return api_url, model, timeout


def _get_tags_url(api_url: str) -> str:
    """Derive the Ollama /api/tags endpoint from the configured generate URL."""
    parsed = urlparse(api_url)
    return urlunparse((parsed.scheme, parsed.netloc, "/api/tags", "", "", ""))


def check_ollama_status(timeout: float = 1.5) -> dict[str, Any]:
    """
    Quickly inspect whether the local Ollama server is running and whether
    the configured model is available.
    """
    api_url, model, _ = _get_config()
    tags_url = _get_tags_url(api_url)
    status: dict[str, Any] = {
        "online": False,
        "model": model,
        "model_available": False,
        "installed_models": [],
        "api_url": api_url,
    }
    try:
        response = requests.get(tags_url, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
        installed = [
            item.get("name", "")
            for item in payload.get("models", [])
            if isinstance(item, dict) and item.get("name")
        ]
        status["online"] = True
        status["installed_models"] = installed
        # Match exact model name or bare tag (e.g. "llama3.2" matching "llama3.2:latest")
        status["model_available"] = any(
            name == model or name == f"{model}:latest" or name.split(":", 1)[0] == model
            for name in installed
        )
    except requests.exceptions.RequestException:
        pass
    except ValueError:
        status["online"] = True
    return status


def _call_ollama(
    prompt: str,
    options: dict[str, Any] | None = None,
    response_format: str | None = None,
) -> str:
    """Send a non-streaming prompt to Ollama's /api/generate endpoint."""
    api_url, model, timeout = _get_config()
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }
    if options:
        payload["options"] = options
    if response_format:
        payload["format"] = response_format

    try:
        response = requests.post(api_url, json=payload, timeout=timeout)
    except requests.exceptions.ConnectionError as exc:
        logger.warning("Failed to connect to Ollama at %s: %s", api_url, exc)
        raise OllamaConnectionError(
            "Smart assistance is temporarily unavailable. Please try again shortly, "
            "or enter the description and price manually."
        ) from exc
    except requests.exceptions.Timeout as exc:
        logger.warning("Ollama request timed out after %ss.", timeout)
        raise OllamaConnectionError(
            "Generating product details took too long. Please try again, "
            "or enter the description and price manually."
        ) from exc
    except requests.exceptions.RequestException as exc:
        logger.exception("Unexpected error communicating with Ollama: %s", exc)
        raise OllamaConnectionError(
            "Smart assistance could not be reached right now. Please try again, "
            "or enter the details manually."
        ) from exc

    if response.status_code == 404:
        logger.error("Ollama model '%s' not found (HTTP 404).", model)
        raise OllamaResponseError(
            "Automatic enhancement is currently unavailable. Please try again later "
            "or enter the details manually."
        )

    try:
        response.raise_for_status()
    except requests.exceptions.HTTPError as exc:
        logger.error("Ollama HTTP error %s: %s", response.status_code, response.text[:200])
        raise OllamaResponseError(
            "We couldn't generate that detail right now. Please try again or enter it manually."
        ) from exc

    try:
        data = response.json()
    except ValueError as exc:
        logger.error("Invalid JSON received from Ollama.")
        raise OllamaResponseError(
            "We received an unexpected response while enhancing your product. Please try again."
        ) from exc

    if not isinstance(data, dict):
        logger.error("Unexpected non-dict payload from Ollama: %r", type(data))
        raise OllamaResponseError(
            "We received an unexpected response while enhancing your product. Please try again."
        )

    if data.get("error"):
        logger.error("Ollama returned error payload: %s", data["error"])
        raise OllamaResponseError(
            "We couldn't automatically generate this detail right now. Please try again or enter it manually."
        )

    text = data.get("response")
    if not isinstance(text, str) or not text.strip():
        logger.warning("Ollama returned an empty response string.")
        raise OllamaResponseError(
            "We couldn't automatically generate this detail right now. Please try again or enter it manually."
        )

    return text.strip()


def _clean_description(raw_text: str) -> str:
    """Clean stray quotes, markdown wrappers, or filler headings from generated copy."""
    text = raw_text.strip()
    # Strip matching wrapping quotes if present
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        text = text[1:-1].strip()
    # Remove common AI preamble line if model ignores instructions
    text = re.sub(
        r"^(?:here(?:'s| is)\s+(?:a|an|the)\s+[^\n:]{0,60}:\s*)+",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    # Collapse excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def generate_product_description(product_name: str, category: str) -> str:
    """
    Generate an attractive, professional e-commerce product description
    using the local Ollama LLM.

    Args:
        product_name: Name of the product.
        category: Category the product belongs to.

    Returns:
        A cleaned, non-empty product description string.

    Raises:
        ValueError: If product_name or category is empty.
        OllamaConnectionError: If Ollama is unreachable or times out.
        OllamaResponseError: If Ollama returns an invalid or empty description.
    """
    name = (product_name or "").strip()
    cat = (category or "").strip()
    if not name or not cat:
        raise ValueError("Both product name and category are required to generate a description.")

    prompt = (
        "You are an expert e-commerce copywriter.\n"
        f"Write an attractive, professional, and unique product description for the following item:\n"
        f"- Product Name: {name}\n"
        f"- Category: {cat}\n\n"
        "Requirements:\n"
        "- Highlight key features, practical benefits, and customer appeal.\n"
        "- Keep it concise and engaging (80 to 130 words, 1 or 2 short paragraphs).\n"
        "- Write in plain text only (no markdown headings, no bullet symbols, no surrounding quotes).\n"
        "- Do not include any preamble like 'Here is a description:'. Return only the product description.\n"
        "- Do not mention a price."
    )

    raw_response = _call_ollama(
        prompt,
        options={"temperature": 0.7, "num_predict": 260},
    )
    description = _clean_description(raw_response)

    if len(description) < MIN_DESCRIPTION_LENGTH:
        logger.warning("Generated description too short: %r", description)
        raise OllamaResponseError(
            "We couldn't create a complete description right now. Please try again or write one manually."
        )

    return description


def _parse_price_to_decimal(raw_text: str) -> Decimal:
    """
    Strictly parse a single positive numeric INR price from the LLM response.

    Rejects ranges (e.g., '500-1000'), multiple ambiguous numbers, non-numeric
    responses, zero/negative values, and amounts exceeding the DB field limit.
    """
    cleaned = raw_text.strip()
    # Remove common INR currency markers
    cleaned = re.sub(r"(?i)\b(?:INR|RS\.?|RUPEES?)\b", "", cleaned)
    cleaned = cleaned.replace("₹", "").strip()
    # Strip trailing period/exclamation/quotes
    cleaned = cleaned.strip("\"'`.,;: ")

    # Normalize standard Western/Indian thousands commas inside numbers
    normalized = re.sub(r"(?<=\d),(?=\d)", "", cleaned)

    # First check: entire cleaned response is a single number
    if re.fullmatch(r"\d+(?:\.\d+)?", normalized):
        numeric_str = normalized
    else:
        # Reject obvious price ranges like "500-1000" or "500 to 1000"
        if re.search(r"\d+\s*(?:-|–|—|\bto\b)\s*\d+", normalized, flags=re.IGNORECASE):
            logger.warning("Model returned price range: %r", raw_text[:120])
            raise OllamaResponseError(
                "We couldn't suggest a single price for this product. "
                "Please try again or enter a price manually."
            )
        # Fallback: extract numbers only if there is unambiguously one number
        matches = re.findall(r"(?<![A-Za-z0-9.])-?\d+(?:\.\d+)?(?![A-Za-z0-9.])", normalized)
        if len(matches) != 1:
            logger.warning("Model returned ambiguous price format: %r", raw_text[:120])
            raise OllamaResponseError(
                "We couldn't suggest a valid price for this product. "
                "Please try again or enter a price manually."
            )
        numeric_str = matches[0]

    try:
        value = Decimal(numeric_str).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    except InvalidOperation as exc:
        logger.warning("Failed to convert price %r to Decimal", raw_text[:120])
        raise OllamaResponseError(
            "We couldn't suggest a valid price for this product. "
            "Please try again or enter a price manually."
        ) from exc

    if value <= Decimal("0.00"):
        logger.warning("Model returned non-positive price: %s", value)
        raise OllamaResponseError(
            "We couldn't suggest a valid price for this product. "
            "Please try again or enter a price manually."
        )

    if value > MAX_ALLOWED_PRICE:
        logger.warning("Model returned out-of-range price: %s", value)
        raise OllamaResponseError(
            "We couldn't suggest a reasonable price for this product. "
            "Please try again or enter a price manually."
        )

    return value


def _build_pricing_prompt(
    product_name: str,
    category: str,
    description: str,
    condition: str,
    baseline: PricingBaseline,
    brand: str = "",
    model_name: str = "",
    specifications: str = "",
    pricing_strategy: str = "balanced",
    correction_note: str = "",
) -> str:
    """Construct a reference-grounded pricing prompt requiring structured JSON."""
    ref_lines = []
    for idx, match in enumerate(baseline.matches, start=1):
        ref = match.reference
        spec_text = f" | Specs: {ref.specifications}" if ref.specifications else ""
        brand_text = f" | Brand: {ref.brand}" if ref.brand else ""
        model_text = f" | Model: {ref.model_name}" if ref.model_name else ""
        ref_lines.append(
            f"{idx}. {ref.product_name}{brand_text}{model_text}{spec_text} "
            f"| Condition: {ref.condition} | Observed INR Price: {ref.price:.2f} "
            f"| Source: {ref.source_note}"
        )
    references_block = "\n".join(ref_lines)
    desc_line = f"- Description/Specs: {description}\n" if description else ""
    brand_line = f"- Brand: {brand}\n" if brand else ""
    model_line = f"- Model: {model_name}\n" if model_name else ""
    specs_line = f"- Product specifications/features: {specifications}\n" if specifications else ""
    strategy_guidance = PRICING_STRATEGIES[pricing_strategy]
    correction_block = f"\nIMPORTANT CORRECTION:\n{correction_note}\n" if correction_note else ""

    return (
        "You are an Indian e-commerce pricing specialist.\n"
        "Analyze the product below and recommend a realistic selling price in INR "
        "strictly grounded in the supplied verified comparable market prices.\n\n"
        "TARGET PRODUCT:\n"
        f"- Product Name: {product_name}\n"
        f"{brand_line}"
        f"{model_line}"
        f"- Category: {category}\n"
        f"- Condition: {condition}\n"
        f"- Shop pricing strategy: {pricing_strategy} — {strategy_guidance}\n"
        f"{specs_line}"
        f"{desc_line}\n"
        "VERIFIED COMPARABLE MARKET PRICES (INR):\n"
        f"{references_block}\n\n"
        "COMPUTED REFERENCE SUMMARY (INR):\n"
        f"- Comparable count: {len(baseline.matches)}\n"
        f"- Median reference price: {baseline.median_price:.2f}\n"
        f"- Lowest comparable: {baseline.min_price:.2f}\n"
        f"- Highest comparable: {baseline.max_price:.2f}\n"
        f"- Valid pricing range: {baseline.allowed_min:.2f} to {baseline.allowed_max:.2f}\n"
        f"{correction_block}\n"
        "STRICT RULES:\n"
        "- Identify the product, brand positioning, and category correctly.\n"
        "- Base your suggested_price strictly on the supplied comparable references and median.\n"
        "- Never invent external market reference prices.\n"
        "- Never confuse a low-cost accessory with the main product.\n"
        "- Never suggest an extremely low price for a premium product or an inflated price for a budget product.\n"
        "- Return ONLY a valid JSON object matching this exact schema (no markdown fences, no extra text):\n"
        '{"suggested_price": <number>, "currency": "INR", "confidence": "high|medium|low", "reason": "<one concise plain-language sentence>"}'
    )


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a strict JSON object from Ollama's response text."""
    text = raw_text.strip()
    # Strip optional markdown code fences if a model wraps JSON despite format=json
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(text)
    except ValueError as exc:
        logger.warning("Malformed JSON price response: %r", raw_text[:200])
        raise OllamaResponseError(
            "We couldn't interpret the price suggestion right now. Please try again or enter a price manually."
        ) from exc

    if not isinstance(parsed, dict):
        logger.warning("Expected JSON object for price response, got %r", type(parsed))
        raise OllamaResponseError(
            "We couldn't interpret the price suggestion right now. Please try again or enter a price manually."
        )
    return parsed


def _parse_structured_price_response(
    raw_text: str,
    baseline: PricingBaseline,
) -> tuple[Decimal, str, str]:
    """
    Validate the structured JSON pricing payload against schema and reference bounds.

    Returns:
        (suggested_price, confidence, reason)
    """
    data = _extract_json_object(raw_text)

    required_keys = {"suggested_price", "currency", "confidence", "reason"}
    if set(data) != required_keys:
        raise OllamaResponseError(
            "We couldn't validate the suggested price response. Please try again or enter a price manually."
        )

    raw_currency = data.get("currency")
    currency = raw_currency.strip().upper() if isinstance(raw_currency, str) else ""
    if currency != "INR":
        logger.warning("Unexpected currency in pricing response: %r", currency)
        raise OllamaResponseError(
            "We couldn't validate the suggested price currency. Please try again or enter a price manually."
        )

    raw_price = data.get("suggested_price")
    if isinstance(raw_price, bool) or raw_price is None:
        raise OllamaResponseError(
            "We couldn't suggest a valid price for this product. Please try again or enter a price manually."
        )
    if isinstance(raw_price, (int, float)):
        try:
            price = Decimal(str(raw_price))
            if not price.is_finite():
                raise InvalidOperation
            price = price.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        except InvalidOperation as exc:
            raise OllamaResponseError(
                "We couldn't suggest a valid price for this product. Please try again or enter a price manually."
            ) from exc
    elif isinstance(raw_price, str):
        price = _parse_price_to_decimal(raw_price)
    else:
        raise OllamaResponseError(
            "We couldn't suggest a valid price for this product. Please try again or enter a price manually."
        )

    if price <= Decimal("0.00") or price > MAX_ALLOWED_PRICE:
        raise OllamaResponseError(
            "We couldn't suggest a valid price for this product. Please try again or enter a price manually."
        )

    raw_confidence = data.get("confidence")
    if not isinstance(raw_confidence, str):
        raise OllamaResponseError(
            "We couldn't validate the suggested price confidence. Please try again or enter a price manually."
        )
    raw_conf = raw_confidence.strip().lower()
    if raw_conf not in CONFIDENCE_RANK:
        raise OllamaResponseError(
            "We couldn't validate the suggested price confidence. Please try again or enter a price manually."
        )
    # Never let the model overstate confidence beyond the underlying reference quality
    if CONFIDENCE_RANK[raw_conf] > CONFIDENCE_RANK[baseline.confidence]:
        confidence = baseline.confidence
    else:
        confidence = raw_conf

    raw_reason = data.get("reason")
    if not isinstance(raw_reason, str) or not raw_reason.strip():
        raise OllamaResponseError(
            "We couldn't validate the suggested price explanation. Please try again or enter a price manually."
        )
    reason = raw_reason.strip()
    # Sanitize any accidental technical terms from reason text
    reason = re.sub(r"\b(?:ollama|llm|llama\S*|model|api|json)\b", "pricing data", reason, flags=re.IGNORECASE)
    reason = reason[:240]

    return price, confidence, reason


def predict_product_price_estimate(
    product_name: str,
    category: str,
    description: str = "",
    condition: str = "new",
    brand: str = "",
    model_name: str = "",
    specifications: str = "",
    pricing_strategy: str = "balanced",
) -> PriceEstimate:
    """
    Produce an evidence-based INR price suggestion grounded in local
    MarketPriceReference comparables and validated structured JSON from Ollama.

    Raises:
        ValueError: If product_name or category is empty.
        PriceUnavailableError: If no reliable comparable references exist.
        OllamaConnectionError: If Ollama is unreachable or times out.
        OllamaResponseError: If Ollama fails to return a valid, in-range JSON estimate.
    """
    name = (product_name or "").strip()
    cat = (category or "").strip()
    desc = (description or "").strip()
    cond = (condition or "new").strip().lower()
    strategy = (pricing_strategy or "balanced").strip().lower()
    if not name or not cat:
        raise ValueError("Both product name and category are required to suggest a price.")
    if strategy not in PRICING_STRATEGIES:
        raise ValueError("Choose a valid pricing strategy.")

    baseline = get_pricing_baseline(
        product_name=name,
        category=cat,
        description=desc,
        condition=cond,
        brand=brand,
        model_name=model_name,
        specifications=specifications,
    )
    if baseline is None:
        raise PriceUnavailableError(
            "Unable to determine a reliable market price. Please enter a selling price manually."
        )

    prompt = _build_pricing_prompt(
        name, cat, desc, cond, baseline, brand, model_name, specifications, strategy
    )
    raw_response = _call_ollama(
        prompt,
        options={"temperature": 0.1, "num_predict": 180},
        response_format="json",
    )
    price, confidence, reason = _parse_structured_price_response(raw_response, baseline)

    # Reject unrealistic values outside the reference-derived bounds; allow one correction retry.
    if price < baseline.allowed_min or price > baseline.allowed_max:
        logger.warning(
            "Initial AI price %s for '%s' fell outside reference bounds [%s, %s]. Requesting correction.",
            price,
            name,
            baseline.allowed_min,
            baseline.allowed_max,
        )
        correction = (
            f"Your previous suggested_price ({price:.2f}) was outside the realistic range "
            f"supported by the verified comparable listings ({baseline.allowed_min:.2f} to "
            f"{baseline.allowed_max:.2f}, median {baseline.median_price:.2f}). "
            "Provide a corrected price strictly inside this range based on the supplied references."
        )
        retry_prompt = _build_pricing_prompt(
            name,
            cat,
            desc,
            cond,
            baseline,
            brand,
            model_name,
            specifications,
            strategy,
            correction_note=correction,
        )
        retry_raw = _call_ollama(
            retry_prompt,
            options={"temperature": 0.0, "num_predict": 180},
            response_format="json",
        )
        price, confidence, reason = _parse_structured_price_response(retry_raw, baseline)
        if price < baseline.allowed_min or price > baseline.allowed_max:
            logger.warning(
                "Corrected AI price %s for '%s' still outside bounds [%s, %s]. Rejecting.",
                price,
                name,
                baseline.allowed_min,
                baseline.allowed_max,
            )
            raise OllamaResponseError(
                "Unable to determine a reliable market price. Please enter a selling price manually."
            )

    return PriceEstimate(
        suggested_price=price,
        currency="INR",
        confidence=confidence,
        reason=reason,
        reference_count=len(baseline.matches),
        median_reference_price=baseline.median_price,
        min_reference_price=baseline.min_price,
        max_reference_price=baseline.max_price,
    )


def predict_product_price(
    product_name: str,
    category: str,
    description: str = "",
    condition: str = "new",
    brand: str = "",
    model_name: str = "",
    specifications: str = "",
    pricing_strategy: str = "balanced",
) -> Decimal:
    """Return the validated suggested INR price as a Decimal."""
    return predict_product_price_estimate(
        product_name=product_name,
        category=category,
        description=description,
        condition=condition,
        brand=brand,
        model_name=model_name,
        specifications=specifications,
        pricing_strategy=pricing_strategy,
    ).suggested_price

