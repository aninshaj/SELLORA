from decimal import Decimal

from django.core.validators import MinValueValidator
from django.db import models


class Product(models.Model):
    """Represents an e-commerce product with optional AI-generated details."""

    CONFIDENCE_CHOICES = [
        ("high", "High"),
        ("medium", "Medium"),
        ("low", "Low"),
    ]

    id = models.AutoField(primary_key=True)
    product_name = models.CharField(max_length=200)
    brand = models.CharField(max_length=100, blank=True, default="")
    model_name = models.CharField(max_length=120, blank=True, default="")
    category = models.CharField(max_length=100)
    specifications = models.TextField(blank=True, default="")
    description = models.TextField(blank=True, default="")
    price = models.DecimalField(
        max_digits=12,
        decimal_places=2,
        validators=[MinValueValidator(Decimal("0.01"))],
        help_text="Selling price in Indian Rupees (INR).",
    )
    is_description_ai_generated = models.BooleanField(default=False)
    is_price_ai_generated = models.BooleanField(default=False)
    price_confidence = models.CharField(
        max_length=10,
        blank=True,
        default="",
        choices=CONFIDENCE_CHOICES,
        help_text="Confidence level of the reference-based price suggestion.",
    )
    price_reference_count = models.PositiveIntegerField(
        default=0,
        help_text="Number of comparable reference listings used for the suggestion.",
    )
    price_reason = models.TextField(
        blank=True,
        default="",
        help_text="Brief explanation for the suggested price.",
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at", "-id"]
        verbose_name = "Product"
        verbose_name_plural = "Products"

    def __str__(self) -> str:
        return f"{self.product_name} ({self.category})"


class MarketPriceReference(models.Model):
    """Verified Indian market reference price used to ground AI price suggestions."""

    CONDITION_CHOICES = [
        ("new", "New"),
        ("refurbished", "Refurbished"),
        ("used", "Used"),
    ]

    id = models.AutoField(primary_key=True)
    product_name = models.CharField(max_length=200)
    brand = models.CharField(max_length=100, blank=True, default="")
    model_name = models.CharField(max_length=120, blank=True, default="")
    category = models.CharField(max_length=100)
    specifications = models.TextField(
        blank=True,
        default="",
        help_text="Key specs or variant details (e.g. 128GB, i5 16GB RAM, solid wood).",
    )
    condition = models.CharField(
        max_length=20,
        choices=CONDITION_CHOICES,
        default="new",
    )
    price = models.DecimalField(
        max_digits=12,
        decimal_places=2,
        validators=[MinValueValidator(Decimal("0.01"))],
        help_text="Observed retail selling price in Indian Rupees (INR).",
    )
    source_note = models.CharField(
        max_length=500,
        help_text="Source or verification note (include retailer/source and date checked).",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["category", "brand", "product_name"]
        verbose_name = "Market Price Reference"
        verbose_name_plural = "Market Price References"

    def __str__(self) -> str:
        return f"{self.product_name} — ₹{self.price}"
