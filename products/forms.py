from decimal import Decimal

from django import forms

from .models import Product


class ProductForm(forms.ModelForm):
    """Form for creating products where description and price are optional."""

    PRICING_STRATEGY_CHOICES = [
        ("competitive", "Competitive"),
        ("balanced", "Balanced"),
        ("premium", "Premium"),
    ]

    pricing_strategy = forms.ChoiceField(
        required=False,
        initial="balanced",
        choices=PRICING_STRATEGY_CHOICES,
        label="Pricing Strategy",
        widget=forms.Select(attrs={"class": "form-select"}),
    )
    price_suggestion_token = forms.CharField(
        required=False,
        widget=forms.HiddenInput(),
    )
    description = forms.CharField(
        required=False,
        label="Product Description",
        widget=forms.Textarea(
            attrs={
                "class": "form-control",
                "rows": 4,
                "placeholder": "Write a description or leave blank to generate one automatically.",
            }
        ),
    )
    price = forms.DecimalField(
        required=False,
        max_digits=12,
        decimal_places=2,
        label="Price in INR",
        widget=forms.NumberInput(
            attrs={
                "class": "form-control",
                "step": "0.01",
                "min": "0.01",
                "placeholder": "Enter your price or leave blank for an AI suggestion.",
            }
        ),
    )
    condition = forms.ChoiceField(
        required=False,
        initial="new",
        label="Condition",
        choices=[
            ("new", "New"),
            ("refurbished", "Refurbished"),
            ("used", "Used"),
        ],
        widget=forms.Select(attrs={"class": "form-select"}),
    )

    class Meta:
        model = Product
        fields = [
            "product_name",
            "brand",
            "model_name",
            "category",
            "specifications",
            "description",
            "price",
        ]
        labels = {
            "product_name": "Product Name",
            "brand": "Brand",
            "model_name": "Model",
            "category": "Category",
            "specifications": "Specifications & Features",
        }
        widgets = {
            "product_name": forms.TextInput(
                attrs={
                    "class": "form-control",
                    "placeholder": "e.g. Wireless Noise-Cancelling Headphones",
                    "autocomplete": "off",
                }
            ),
            "category": forms.TextInput(
                attrs={
                    "class": "form-control",
                    "placeholder": "e.g. Electronics",
                    "list": "category-suggestions",
                    "autocomplete": "off",
                }
            ),
            "brand": forms.TextInput(
                attrs={
                    "class": "form-control",
                    "placeholder": "e.g. Apple",
                    "autocomplete": "off",
                }
            ),
            "model_name": forms.TextInput(
                attrs={
                    "class": "form-control",
                    "placeholder": "e.g. iPhone 15",
                    "autocomplete": "off",
                }
            ),
            "specifications": forms.Textarea(
                attrs={
                    "class": "form-control",
                    "rows": 2,
                    "placeholder": "e.g. 128GB storage, 6.1-inch display",
                }
            ),
        }

    def clean_product_name(self) -> str:
        name = (self.cleaned_data.get("product_name") or "").strip()
        if not name:
            raise forms.ValidationError("Product name is required.")
        if len(name) < 2:
            raise forms.ValidationError("Product name must be at least 2 characters long.")
        return name

    def clean_category(self) -> str:
        category = (self.cleaned_data.get("category") or "").strip()
        if not category:
            raise forms.ValidationError("Category is required.")
        if len(category) < 2:
            raise forms.ValidationError("Category must be at least 2 characters long.")
        return category

    def clean_description(self) -> str:
        return (self.cleaned_data.get("description") or "").strip()

    def clean_price(self) -> Decimal | None:
        price = self.cleaned_data.get("price")
        if price is None:
            return None
        if price <= Decimal("0.00"):
            raise forms.ValidationError("Price must be a positive number greater than 0.")
        return price

