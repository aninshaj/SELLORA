import hashlib
from decimal import Decimal, InvalidOperation

from django.contrib import messages
from django.core import signing
from django.core.exceptions import ValidationError
from django.db.models import Avg, Q
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from .ai_service import (
    OllamaError,
    PriceUnavailableError,
    generate_product_description,
    predict_product_price_estimate,
)
from .forms import ProductForm
from .models import Product

SUGGESTED_CATEGORIES = [
    "Electronics",
    "Clothing & Apparel",
    "Home & Kitchen",
    "Beauty & Personal Care",
    "Sports & Fitness",
    "Books & Stationery",
    "Groceries & Gourmet",
    "Toys & Games",
    "Accessories",
    "Furniture",
]

SORT_OPTIONS = {
    "newest": ("-created_at", "-id"),
    "oldest": ("created_at", "id"),
    "price_asc": ("price", "-created_at", "-id"),
    "price_desc": ("-price", "-created_at", "-id"),
}

PRICE_SUGGESTION_SALT = "sellora.product-price-suggestion"


def _price_suggestion_identity(product, condition, pricing_strategy):
    return {
        "product_name": product.product_name,
        "brand": product.brand,
        "model_name": product.model_name,
        "category": product.category,
        "specifications": product.specifications,
        "description_hash": hashlib.sha256(
            product.description.encode("utf-8")
        ).hexdigest(),
        "condition": condition,
        "pricing_strategy": pricing_strategy,
    }


def _load_price_suggestion(token):
    if not token:
        return None
    try:
        payload = signing.loads(token, salt=PRICE_SUGGESTION_SALT, max_age=86400)
    except signing.BadSignature:
        return None
    return payload if isinstance(payload, dict) else None


def dashboard(request):
    """Home dashboard displaying summary stats and recent products."""
    products_qs = Product.objects.all()
    total_products = products_qs.count()
    ai_descriptions_count = products_qs.filter(is_description_ai_generated=True).count()
    ai_prices_count = products_qs.filter(is_price_ai_generated=True).count()
    avg_price = products_qs.aggregate(avg=Avg("price"))["avg"]
    recent_products = products_qs[:5]

    context = {
        "total_products": total_products,
        "ai_descriptions_count": ai_descriptions_count,
        "ai_prices_count": ai_prices_count,
        "avg_price": avg_price,
        "recent_products": recent_products,
    }
    return render(request, "products/dashboard.html", context)


def add_product(request):
    """
    Add a new product. Automatically enhances missing description
    and/or price (in INR) before saving.
    """
    if request.method == "POST":
        form = ProductForm(request.POST)
        if form.is_valid():
            product = form.save(commit=False)
            manual_description = (form.cleaned_data.get("description") or "").strip()
            manual_price = form.cleaned_data.get("price")
            condition = (form.cleaned_data.get("condition") or "new").strip().lower()
            pricing_strategy = (
                form.cleaned_data.get("pricing_strategy") or "balanced"
            ).strip().lower()
            price_suggestion = _load_price_suggestion(
                form.cleaned_data.get("price_suggestion_token")
            )
            desc_generated = False
            price_generated = False

            try:
                # 1. Generate description if left blank
                if not manual_description:
                    generated_desc = generate_product_description(
                        product.product_name, product.category
                    )
                    if not generated_desc or not generated_desc.strip():
                        raise OllamaError(
                            "We couldn't generate a description right now. Please try again or write one manually."
                        )
                    product.description = generated_desc.strip()
                    product.is_description_ai_generated = True
                    desc_generated = True
                else:
                    product.description = manual_description
                    desc_generated = False

                identity = _price_suggestion_identity(
                    product, condition, pricing_strategy
                )
                suggestion_matches = (
                    price_suggestion is not None
                    and price_suggestion.get("identity") == identity
                )
                if price_suggestion is not None:
                    prior_identity = price_suggestion.get("identity", {})
                    desc_generated = (
                        isinstance(prior_identity, dict)
                        and bool(price_suggestion.get("description_ai_generated"))
                        and prior_identity.get("description_hash")
                        == identity["description_hash"]
                    )
                product.is_description_ai_generated = desc_generated

                # 2. Suggest price from verified local references when left blank.
                if manual_price is None:
                    estimate = predict_product_price_estimate(
                        product.product_name,
                        product.category,
                        manual_description,
                        condition=condition,
                        brand=product.brand,
                        model_name=product.model_name,
                        specifications=product.specifications,
                        pricing_strategy=pricing_strategy,
                    )
                    product.price = estimate.suggested_price
                    preview_data = request.POST.copy()
                    preview_data["description"] = product.description
                    preview_data["price"] = str(estimate.suggested_price)
                    preview_data["condition"] = condition
                    preview_data["pricing_strategy"] = pricing_strategy
                    preview_data["price_suggestion_token"] = signing.dumps(
                        {
                            "identity": identity,
                            "description_ai_generated": desc_generated,
                            "suggested_price": str(estimate.suggested_price),
                            "confidence": estimate.confidence,
                            "reference_count": estimate.reference_count,
                            "reason": estimate.reason,
                        },
                        salt=PRICE_SUGGESTION_SALT,
                    )
                    preview_form = ProductForm(preview_data)
                    if not preview_form.is_valid():
                        raise ValueError(
                            "We couldn't prepare the price suggestion. Please review the product details."
                        )
                    messages.info(
                        request,
                        "Review the AI Suggested Price below. You can edit it before saving.",
                    )
                    return render(
                        request,
                        "products/add_product.html",
                        {
                            "form": preview_form,
                            "suggested_categories": SUGGESTED_CATEGORIES,
                            "pricing_estimate": estimate,
                        },
                    )
                else:
                    product.price = manual_price
                    try:
                        signed_price = Decimal(
                            price_suggestion["suggested_price"]
                        ) if suggestion_matches else None
                    except (KeyError, InvalidOperation, TypeError):
                        signed_price = None
                    price_generated = (
                        suggestion_matches
                        and signed_price == manual_price
                        and price_suggestion.get("confidence")
                        in dict(Product.CONFIDENCE_CHOICES)
                    )
                    product.is_price_ai_generated = price_generated
                    if price_generated:
                        product.price_confidence = price_suggestion["confidence"]
                        product.price_reference_count = int(
                            price_suggestion["reference_count"]
                        )
                        product.price_reason = price_suggestion["reason"]
                    else:
                        product.price_confidence = ""
                        product.price_reference_count = 0
                        product.price_reason = ""

                # 3. Validate complete model before saving
                product.full_clean()
                product.save()

            except (PriceUnavailableError, OllamaError, ValueError) as exc:
                # If description was generated successfully before price estimation failed,
                # preserve it in the re-rendered form so the user can just enter a price.
                if desc_generated and product.description:
                    updated_data = request.POST.copy()
                    updated_data["description"] = product.description
                    updated_data["condition"] = condition
                    updated_data["pricing_strategy"] = pricing_strategy
                    updated_data["price_suggestion_token"] = signing.dumps(
                        {
                            "identity": _price_suggestion_identity(
                                product, condition, pricing_strategy
                            ),
                            "description_ai_generated": True,
                        },
                        salt=PRICE_SUGGESTION_SALT,
                    )
                    form = ProductForm(updated_data)
                    form.is_valid()
                form.add_error(
                    "price" if isinstance(exc, PriceUnavailableError) else None,
                    str(exc),
                )
                if isinstance(exc, PriceUnavailableError):
                    messages.warning(request, str(exc))
                else:
                    messages.error(request, str(exc))
                return render(
                    request,
                    "products/add_product.html",
                    {
                        "form": form,
                        "suggested_categories": SUGGESTED_CATEGORIES,
                    },
                )
            except ValidationError as exc:
                form.add_error(None, "; ".join(exc.messages))
                messages.error(
                    request,
                    "Please review the product details and try again.",
                )
                return render(
                    request,
                    "products/add_product.html",
                    {
                        "form": form,
                        "suggested_categories": SUGGESTED_CATEGORIES,
                    },
                )

            if desc_generated and price_generated:
                messages.success(
                    request,
                    f"“{product.product_name}” has been created. "
                    "AI generated the description and suggested the price.",
                )
            elif desc_generated:
                messages.success(
                    request,
                    f"“{product.product_name}” has been created. "
                    "AI generated the description.",
                )
            elif price_generated:
                messages.success(
                    request,
                    f"“{product.product_name}” has been created. "
                    "AI suggested the price.",
                )
            else:
                messages.success(
                    request,
                    f"“{product.product_name}” has been created successfully.",
                )
            return redirect("products:product_detail", pk=product.pk)
        else:
            messages.error(request, "Please check the highlighted fields and try again.")
    else:
        form = ProductForm()

    return render(
        request,
        "products/add_product.html",
        {
            "form": form,
            "suggested_categories": SUGGESTED_CATEGORIES,
        },
    )


def product_list(request):
    """Display all products with search, category filter, sorting, and view toggle."""
    query = (request.GET.get("q") or "").strip()
    selected_category = (request.GET.get("category") or "").strip()
    sort_by = request.GET.get("sort", "newest")
    if sort_by not in SORT_OPTIONS:
        sort_by = "newest"
    view_mode = request.GET.get("view", "table")
    if view_mode not in ("table", "cards"):
        view_mode = "table"

    products = Product.objects.all()
    if query:
        products = products.filter(
            Q(product_name__icontains=query)
            | Q(category__icontains=query)
            | Q(description__icontains=query)
        )
    if selected_category:
        products = products.filter(category__iexact=selected_category)

    products = products.order_by(*SORT_OPTIONS[sort_by])

    categories = (
        Product.objects.values_list("category", flat=True)
        .distinct()
        .order_by("category")
    )

    context = {
        "products": products,
        "categories": categories,
        "query": query,
        "selected_category": selected_category,
        "sort_by": sort_by,
        "view_mode": view_mode,
        "total_count": Product.objects.count(),
    }
    return render(request, "products/product_list.html", context)


def product_detail(request, pk: int):
    """Display full product information with clear enhancement indicators."""
    product = get_object_or_404(Product, pk=pk)
    return render(request, "products/product_detail.html", {"product": product})


@require_POST
def delete_product(request, pk: int):
    """Delete a product after POST confirmation."""
    product = get_object_or_404(Product, pk=pk)
    name = product.product_name
    product.delete()
    messages.success(request, f"“{name}” has been deleted.")
    return redirect("products:product_list")

