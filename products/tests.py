from decimal import Decimal
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import requests
from django.core.exceptions import ValidationError
from django.test import TestCase
from django.urls import reverse

from .ai_service import (
    OllamaConnectionError,
    OllamaResponseError,
    PriceEstimate,
    PriceUnavailableError,
    _parse_price_to_decimal,
    generate_product_description,
    predict_product_price_estimate,
)
from .models import MarketPriceReference, Product
from .pricing import get_pricing_baseline, import_reference_prices_from_csv
from .templatetags.currency_filters import format_inr


def _mock_response(status_code=200, json_data=None, text="", json_side_effect=None):
    resp = Mock()
    resp.status_code = status_code
    resp.text = text
    if json_side_effect is not None:
        resp.json.side_effect = json_side_effect
    else:
        resp.json.return_value = json_data if json_data is not None else {}
    if status_code >= 400:
        resp.raise_for_status.side_effect = requests.exceptions.HTTPError(
            f"HTTP {status_code}"
        )
    else:
        resp.raise_for_status.return_value = None
    return resp


def _create_reference(
    product_name,
    price,
    *,
    brand="",
    model_name="",
    category="Electronics",
    specifications="",
    condition="new",
    source_note="Synthetic test fixture; not a market claim",
):
    return MarketPriceReference.objects.create(
        product_name=product_name,
        brand=brand,
        model_name=model_name,
        category=category,
        specifications=specifications,
        condition=condition,
        price=Decimal(str(price)),
        source_note=source_note,
    )


FORBIDDEN_TECH_TERMS = [
    "ollama",
    "local llm",
    "django",
    "sqlite",
    "python",
    "llama3",
    "data source summary",
    "ai-powered product assistant",
]


class ProductModelAndFilterTests(TestCase):
    def test_product_str_and_defaults(self):
        product = Product.objects.create(
            product_name="Ceramic Coffee Mug",
            category="Home & Kitchen",
            description="Handcrafted ceramic mug designed for hot and cold beverages.",
            price=Decimal("499.00"),
        )
        self.assertEqual(str(product), "Ceramic Coffee Mug (Home & Kitchen)")
        self.assertFalse(product.is_description_ai_generated)
        self.assertFalse(product.is_price_ai_generated)

    def test_negative_price_fails_validation(self):
        product = Product(
            product_name="Test Item",
            category="Misc",
            description="Valid description for testing.",
            price=Decimal("-10.00"),
        )
        with self.assertRaises(ValidationError):
            product.full_clean()

    def test_inr_currency_filter(self):
        self.assertEqual(format_inr(Decimal("499")), "₹499.00")
        self.assertEqual(format_inr(Decimal("2499.5")), "₹2,499.50")
        self.assertEqual(format_inr(Decimal("125000")), "₹1,25,000.00")
        self.assertEqual(format_inr(Decimal("12345678.90")), "₹1,23,45,678.90")
        self.assertEqual(format_inr(None), "—")


class PricingReferenceTests(TestCase):
    def test_supplied_market_reference_csv_supports_six_product_categories(self):
        csv_path = Path(__file__).resolve().parents[1] / "data" / "market_price_references.csv"
        with csv_path.open("r", encoding="utf-8-sig") as csv_file:
            created, updated, errors = import_reference_prices_from_csv(csv_file)

        self.assertGreater(created, 0)
        self.assertEqual(updated, 0)
        self.assertEqual(errors, [])
        examples = [
            ("Apple iPhone 15 (128GB)", "Electronics", "Apple", "iPhone 15", "128GB", "65000.00"),
            ("Samsung Galaxy S25 (128GB)", "Electronics", "Samsung", "Galaxy S25", "128GB", "74999.00"),
            ("Redmi 13C 4G (128GB)", "Electronics", "Redmi", "Redmi 13C", "128GB", "9499.00"),
            ("boAt Rockerz 450 Wireless Headphones", "Electronics", "boAt", "Rockerz 450", "", "1549.00"),
            ("Dell Inspiron 15 Laptop (i5 8GB/512GB)", "Electronics", "Dell", "Inspiron 15", "i5 8GB 512GB", "58500.00"),
            ("Casio Enticer Analog Watch MTP-1308", "Accessories", "Casio", "MTP-1308", "", "3250.00"),
            ("Wooden Office Chair", "Furniture", "", "", "solid wood", "7499.00"),
        ]
        for name, category, brand, model_name, specifications, expected in examples:
            with self.subTest(product=name):
                baseline = get_pricing_baseline(
                    name,
                    category,
                    brand=brand,
                    model_name=model_name,
                    specifications=specifications,
                )
                self.assertIsNotNone(baseline)
                self.assertEqual(baseline.median_price, Decimal(expected))

    def test_comparable_medians_are_category_and_model_specific(self):
        examples = [
            {
                "product_name": "Apple iPhone 15 (128GB)",
                "brand": "Apple",
                "model_name": "iPhone 15",
                "category": "Electronics",
                "specifications": "128GB storage, 5G",
                "prices": ("50990", "65000", "69999"),
                "expected": "65000.00",
            },
            {
                "product_name": "Samsung Galaxy S25 (128GB)",
                "brand": "Samsung",
                "model_name": "Galaxy S25",
                "category": "Electronics",
                "specifications": "128GB storage, 12GB RAM",
                "prices": ("61000", "74999", "80499"),
                "expected": "74999.00",
            },
            {
                "product_name": "boAt Rockerz 450 Headphones",
                "brand": "boAt",
                "model_name": "Rockerz 450",
                "category": "Electronics",
                "specifications": "Wireless Bluetooth headphones",
                "prices": ("1399", "1699"),
                "expected": "1549.00",
            },
            {
                "product_name": "Dell Inspiron 15 Laptop (i5 8GB/512GB)",
                "brand": "Dell",
                "model_name": "Inspiron 15",
                "category": "Electronics",
                "specifications": "Intel Core i5, 8GB RAM, 512GB SSD",
                "prices": ("55000", "62000"),
                "expected": "58500.00",
            },
            {
                "product_name": "Casio Enticer Analog Watch MTP-1308",
                "brand": "Casio",
                "model_name": "MTP-1308",
                "category": "Accessories",
                "specifications": "Analog wristwatch, stainless steel",
                "prices": ("3250", "3995"),
                "expected": "3622.50",
            },
            {
                "product_name": "Wooden Office Chair",
                "brand": "",
                "model_name": "",
                "category": "Furniture",
                "specifications": "Solid wood office chair",
                "prices": ("6500", "6999", "7999", "8999"),
                "expected": "7499.00",
            },
        ]

        for item in examples:
            with self.subTest(product=item["product_name"]):
                for index, price in enumerate(item["prices"]):
                    _create_reference(
                        item["product_name"],
                        price,
                        brand=item["brand"],
                        model_name=item["model_name"],
                        category=item["category"],
                        specifications=item["specifications"],
                        source_note=f"Synthetic test source {index + 1}",
                    )

                baseline = get_pricing_baseline(
                    item["product_name"],
                    item["category"],
                    brand=item["brand"],
                    model_name=item["model_name"],
                    specifications=item["specifications"],
                )
                self.assertIsNotNone(baseline)
                self.assertEqual(baseline.median_price, Decimal(item["expected"]))
                self.assertTrue(baseline.allowed_min > 0)
                MarketPriceReference.objects.all().delete()

    def test_matching_excludes_other_brands_and_unverified_references(self):
        _create_reference(
            "Apple iPhone 15",
            "65000",
            brand="Apple",
            model_name="iPhone 15",
        )
        _create_reference(
            "Samsung Galaxy S25",
            "2499",
            brand="Samsung",
            model_name="Galaxy S25",
        )
        MarketPriceReference.objects.create(
            product_name="Apple iPhone 15",
            brand="Apple",
            model_name="iPhone 15",
            category="Electronics",
            price=Decimal("100.00"),
        )

        baseline = get_pricing_baseline(
            "Apple iPhone 15",
            "Electronics",
            brand="Apple",
            model_name="iPhone 15",
        )

        self.assertIsNotNone(baseline)
        self.assertEqual(baseline.median_price, Decimal("65000.00"))
        self.assertEqual(len(baseline.matches), 1)

    def test_explicit_storage_variant_does_not_match_another_capacity(self):
        _create_reference(
            "Apple iPhone 15 (128GB)",
            "65000",
            brand="Apple",
            model_name="iPhone 15",
            specifications="128GB storage",
            source_note="Synthetic test source A",
        )
        _create_reference(
            "Apple iPhone 15 (256GB)",
            "69999",
            brand="Apple",
            model_name="iPhone 15",
            specifications="256GB storage",
            source_note="Synthetic test source B",
        )

        baseline = get_pricing_baseline(
            "Apple iPhone 15",
            "Electronics",
            brand="Apple",
            model_name="iPhone 15",
            specifications="128GB storage",
        )

        self.assertEqual(baseline.median_price, Decimal("65000.00"))
        self.assertEqual(len(baseline.matches), 1)

    def test_csv_import_preserves_distinct_market_observations(self):
        csv_data = StringIO(
            "product_name,brand,model_name,category,specifications,condition,price,source_note\n"
            "Apple iPhone 15,Apple,iPhone 15,Electronics,128GB,new,50990,Synthetic test source A\n"
            "Apple iPhone 15,Apple,iPhone 15,Electronics,128GB,new,69999,Synthetic test source B\n"
        )

        created, updated, errors = import_reference_prices_from_csv(csv_data)

        self.assertEqual((created, updated, errors), (2, 0, []))
        self.assertEqual(MarketPriceReference.objects.count(), 2)
        baseline = get_pricing_baseline(
            "Apple iPhone 15",
            "Electronics",
            brand="Apple",
            model_name="iPhone 15",
            specifications="128GB",
        )
        self.assertEqual(baseline.median_price, Decimal("60494.50"))

    def test_missing_provenance_is_not_used_for_pricing(self):
        MarketPriceReference.objects.create(
            product_name="Apple iPhone 15",
            brand="Apple",
            model_name="iPhone 15",
            category="Electronics",
            price=Decimal("65000.00"),
        )
        with self.assertRaises(PriceUnavailableError):
            predict_product_price_estimate(
                "Apple iPhone 15",
                "Electronics",
                brand="Apple",
                model_name="iPhone 15",
            )

    def test_used_product_does_not_match_new_condition_reference(self):
        _create_reference(
            "Apple iPhone 15",
            "65000",
            brand="Apple",
            model_name="iPhone 15",
            condition="new",
        )
        with self.assertRaises(PriceUnavailableError):
            predict_product_price_estimate(
                "Apple iPhone 15",
                "Electronics",
                brand="Apple",
                model_name="iPhone 15",
                condition="used",
            )


class AIServiceTests(TestCase):
    @patch("products.ai_service.requests.post")
    def test_generate_description_success_and_cleanup(self, mock_post):
        mock_post.return_value = _mock_response(
            json_data={
                "response": '"Here is a description: Experience crisp studio-grade sound with our wireless headphones built for all-day comfort and deep bass."'
            }
        )
        desc = generate_product_description("Wireless Headphones", "Electronics")
        self.assertIn("Experience crisp studio-grade sound", desc)
        self.assertFalse(desc.lower().startswith("here is a description"))
        sent_payload = mock_post.call_args.kwargs["json"]
        self.assertFalse(sent_payload["stream"])

    def test_generate_description_requires_inputs(self):
        with self.assertRaises(ValueError):
            generate_product_description("", "Electronics")
        with self.assertRaises(ValueError):
            generate_product_description("Earbuds", "   ")

    @patch("products.ai_service.requests.post")
    def test_generate_description_rejects_short_output(self, mock_post):
        mock_post.return_value = _mock_response(json_data={"response": "Too short"})
        with self.assertRaises(OllamaResponseError):
            generate_product_description("Lamp", "Home")

    @patch("products.ai_service.requests.post")
    def test_connection_error_raises_user_friendly_exception(self, mock_post):
        mock_post.side_effect = requests.exceptions.ConnectionError("refused")
        with self.assertRaises(OllamaConnectionError) as ctx:
            generate_product_description("Lamp", "Home")
        self.assertNotIn("ollama", str(ctx.exception).lower())

    @patch("products.ai_service.requests.post")
    def test_timeout_raises_user_friendly_exception(self, mock_post):
        mock_post.side_effect = requests.exceptions.Timeout("timed out")
        _create_reference(
            "Warm LED Desk Lamp",
            "1499",
            category="Home",
            source_note="Synthetic test fixture; not a market claim",
        )
        with self.assertRaises(OllamaConnectionError) as ctx:
            predict_product_price_estimate(
                "Warm LED Desk Lamp", "Home", "Warm LED desk lamp."
            )
        self.assertNotIn("ollama", str(ctx.exception).lower())

    @patch("products.ai_service.requests.post")
    def test_missing_model_404_hides_technical_details(self, mock_post):
        mock_post.return_value = _mock_response(status_code=404, text="model not found")
        with self.assertRaises(OllamaResponseError) as ctx:
            generate_product_description("Lamp", "Home")
        self.assertNotIn("ollama", str(ctx.exception).lower())
        self.assertNotIn("404", str(ctx.exception))

    @patch("products.ai_service.requests.post")
    def test_invalid_json_raises_response_error(self, mock_post):
        mock_post.return_value = _mock_response(json_side_effect=ValueError("bad json"))
        with self.assertRaises(OllamaResponseError) as ctx:
            generate_product_description("Lamp", "Home")
        self.assertNotIn("json", str(ctx.exception).lower())

    def test_parse_price_valid_variants(self):
        self.assertEqual(_parse_price_to_decimal("1499"), Decimal("1499.00"))
        self.assertEqual(_parse_price_to_decimal("₹2,499.5"), Decimal("2499.50"))
        self.assertEqual(_parse_price_to_decimal("INR 1,25,000"), Decimal("125000.00"))
        self.assertEqual(_parse_price_to_decimal("Rs. 899.00."), Decimal("899.00"))
        self.assertEqual(
            _parse_price_to_decimal("Estimated price is 1999."), Decimal("1999.00")
        )

    def test_parse_price_rejects_invalid_values(self):
        for bad in [
            "500-1000",
            "500 to 1000",
            "no price here",
            "0",
            "-250",
            "100 or 200",
            "99999999999",
        ]:
            with self.subTest(raw=bad):
                with self.assertRaises(OllamaResponseError):
                    _parse_price_to_decimal(bad)

    @patch("products.ai_service.requests.post")
    def test_predict_price_success(self, mock_post):
        _create_reference(
            "Smart Fitness Band",
            "2499",
            category="Electronics",
            source_note="Synthetic test fixture; not a market claim",
        )
        mock_post.return_value = _mock_response(
            json_data={
                "response": (
                    '{"suggested_price": 2499, "currency": "INR", '
                    '"confidence": "medium", "reason": "Based on the supplied comparisons."}'
                )
            }
        )
        estimate = predict_product_price_estimate(
            "Smart Fitness Band", "Electronics"
        )
        price = estimate.suggested_price
        self.assertEqual(price, Decimal("2499.00"))
        self.assertIsInstance(price, Decimal)
        sent_payload = mock_post.call_args.kwargs["json"]
        self.assertEqual(sent_payload["format"], "json")
        self.assertIn("VERIFIED COMPARABLE MARKET PRICES", sent_payload["prompt"])
        self.assertIn("Shop pricing strategy: balanced", sent_payload["prompt"])

    @patch("products.ai_service.requests.post")
    def test_structured_price_requires_a_complete_valid_schema(self, mock_post):
        _create_reference(
            "Smart Fitness Band",
            "2499",
            source_note="Synthetic test fixture; not a market claim",
        )
        mock_post.return_value = _mock_response(
            json_data={
                "response": (
                    '{"suggested_price": 2499, "currency": "INR", '
                    '"confidence": "medium"}'
                )
            }
        )
        with self.assertRaises(OllamaResponseError):
            predict_product_price_estimate("Smart Fitness Band", "Electronics")

    @patch("products.ai_service.requests.post")
    def test_out_of_range_price_is_corrected_or_rejected(self, mock_post):
        _create_reference(
            "Apple iPhone 15",
            "65000",
            brand="Apple",
            model_name="iPhone 15",
            specifications="128GB",
        )
        mock_post.side_effect = [
            _mock_response(
                json_data={
                    "response": (
                        '{"suggested_price": 2499, "currency": "INR", '
                        '"confidence": "high", "reason": "An unsupported estimate."}'
                    )
                }
            ),
            _mock_response(
                json_data={
                    "response": (
                        '{"suggested_price": 65000, "currency": "INR", '
                        '"confidence": "high", "reason": "Based on the supplied comparisons."}'
                    )
                }
            ),
        ]

        estimate = predict_product_price_estimate(
            "Apple iPhone 15",
            "Electronics",
            brand="Apple",
            model_name="iPhone 15",
            specifications="128GB",
        )

        self.assertEqual(estimate.suggested_price, Decimal("65000.00"))
        self.assertEqual(mock_post.call_count, 2)

    @patch("products.ai_service.requests.post")
    def test_non_finite_json_price_is_rejected(self, mock_post):
        _create_reference(
            "Smart Fitness Band",
            "2499",
            source_note="Synthetic test fixture; not a market claim",
        )
        mock_post.return_value = _mock_response(
            json_data={
                "response": (
                    '{"suggested_price": NaN, "currency": "INR", '
                    '"confidence": "medium", "reason": "Invalid."}'
                )
            }
        )
        with self.assertRaises(OllamaResponseError):
            predict_product_price_estimate("Smart Fitness Band", "Electronics")


class SelloraViewAndBrandingTests(TestCase):
    def _confirm_suggested_price(self, response, original_data, price=None):
        data = dict(original_data)
        data["description"] = response.context["form"]["description"].value()
        data["price"] = price or response.context["form"]["price"].value()
        data["price_suggestion_token"] = response.context["form"][
            "price_suggestion_token"
        ].value()
        data["pricing_strategy"] = "balanced"
        return self.client.post(reverse("products:add_product"), data, follow=True)

    def _assert_no_technical_leaks(self, html: str, page_name: str):
        lower = html.lower()
        for term in FORBIDDEN_TECH_TERMS:
            self.assertNotIn(
                term,
                lower,
                f"Forbidden technical term '{term}' leaked on {page_name}!",
            )

    def test_all_pages_show_sellora_branding_and_hide_tech_details(self):
        product = Product.objects.create(
            product_name="USB-C Hub",
            category="Electronics",
            description="7-in-1 aluminum USB-C hub with HDMI and SD card reader.",
            price=Decimal("1999.00"),
            is_description_ai_generated=True,
            is_price_ai_generated=True,
        )

        pages = [
            ("dashboard", reverse("products:dashboard")),
            ("add_product", reverse("products:add_product")),
            ("product_list", reverse("products:product_list")),
            ("product_detail", reverse("products:product_detail", args=[product.pk])),
        ]
        for name, url in pages:
            with self.subTest(page=name):
                response = self.client.get(url)
                self.assertEqual(response.status_code, 200)
                html = response.content.decode("utf-8")
                self.assertIn("SELLORA", html)
                self.assertIn("&copy; 2026 SELLORA. All rights reserved.", html)
                self.assertNotIn("{{", html)
                self.assertNotIn("}}", html)
                self.assertNotIn("{%", html)
                self.assertNotIn("%}", html)
                self._assert_no_technical_leaks(html, name)

    def test_dashboard_renders_stats_and_welcome_copy(self):
        Product.objects.create(
            product_name="USB-C Hub",
            category="Electronics",
            description="7-in-1 aluminum USB-C hub with HDMI and SD card reader.",
            price=Decimal("1999.00"),
            is_description_ai_generated=True,
            is_price_ai_generated=True,
        )
        response = self.client.get(reverse("products:dashboard"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Manage Your Products Smarter")
        self.assertContains(response, "AI-Generated Descriptions")
        self.assertContains(response, "AI-Suggested Prices")
        self.assertContains(response, "Average Product Price")
        self.assertContains(response, "USB-C Hub")
        self.assertContains(response, "₹1,999.00")

    @patch("products.views.predict_product_price_estimate")
    @patch("products.views.generate_product_description")
    def test_add_product_generates_both_and_redirects_to_detail(
        self, mock_desc, mock_price
    ):
        mock_desc.return_value = (
            "Sleek insulated stainless steel bottle keeps drinks cold for 24 hours and hot for 12 hours."
        )
        mock_price.return_value = PriceEstimate(
            Decimal("899.00"), "INR", "medium", "Based on references.", 2,
            Decimal("899.00"), Decimal("799.00"), Decimal("999.00")
        )

        data = {
            "product_name": "Insulated Water Bottle",
            "brand": "Acme",
            "model_name": "Trail 750",
            "category": "Sports & Fitness",
            "specifications": "750ml stainless steel, insulated",
            "description": "",
            "price": "",
        }
        response = self.client.post(reverse("products:add_product"), data)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(Product.objects.count(), 0)
        self.assertContains(response, "AI Suggested Price: ₹899.00")
        self.assertContains(response, "Save Product")
        response = self._confirm_suggested_price(response, data)
        product = Product.objects.get(product_name="Insulated Water Bottle")
        self.assertRedirects(
            response, reverse("products:product_detail", args=[product.pk])
        )
        self.assertTrue(product.is_description_ai_generated)
        self.assertTrue(product.is_price_ai_generated)
        self.assertEqual(product.price, Decimal("899.00"))
        self.assertEqual(product.brand, "Acme")
        self.assertEqual(product.model_name, "Trail 750")
        self.assertEqual(product.specifications, "750ml stainless steel, insulated")
        self.assertContains(
            response, "AI generated the description and suggested the price."
        )
        self.assertContains(response, "Product Enhancement Summary")
        self.assertContains(response, "Pricing Confidence")
        mock_desc.assert_called_once_with("Insulated Water Bottle", "Sports & Fitness")
        mock_price.assert_called_once_with(
            "Insulated Water Bottle",
            "Sports & Fitness",
            "",
            condition="new",
            brand="Acme",
            model_name="Trail 750",
            specifications="750ml stainless steel, insulated",
            pricing_strategy="balanced",
        )

    @patch("products.views.predict_product_price_estimate")
    @patch("products.views.generate_product_description")
    def test_add_product_preserves_manual_description_only_ai_price(
        self, mock_desc, mock_price
    ):
        mock_price.return_value = PriceEstimate(
            Decimal("1299.00"), "INR", "medium", "Based on references.", 2,
            Decimal("1299.00"), Decimal("1199.00"), Decimal("1399.00")
        )

        data = {
            "product_name": "Cotton Kurta",
            "category": "Clothing & Apparel",
            "description": "Breathable handloom cotton kurta tailored for daily comfort.",
            "price": "",
        }
        response = self.client.post(reverse("products:add_product"), data)
        response = self._confirm_suggested_price(response, data)
        product = Product.objects.get(product_name="Cotton Kurta")
        self.assertRedirects(
            response, reverse("products:product_detail", args=[product.pk])
        )
        self.assertFalse(product.is_description_ai_generated)
        self.assertTrue(product.is_price_ai_generated)
        self.assertEqual(
            product.description,
            "Breathable handloom cotton kurta tailored for daily comfort.",
        )
        mock_desc.assert_not_called()
        mock_price.assert_called_once()

    @patch("products.views.predict_product_price_estimate")
    def test_user_can_edit_ai_suggested_price_before_saving(self, mock_price):
        mock_price.return_value = PriceEstimate(
            Decimal("899.00"), "INR", "medium", "Based on references.", 2,
            Decimal("899.00"), Decimal("799.00"), Decimal("999.00")
        )
        data = {
            "product_name": "Insulated Water Bottle",
            "category": "Sports & Fitness",
            "description": "Double-wall stainless steel water bottle.",
            "price": "",
        }

        preview = self.client.post(reverse("products:add_product"), data)
        response = self._confirm_suggested_price(preview, data, price="925.00")

        product = Product.objects.get(product_name="Insulated Water Bottle")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(product.price, Decimal("925.00"))
        self.assertFalse(product.is_price_ai_generated)
        self.assertEqual(product.price_confidence, "")

    @patch("products.views.predict_product_price_estimate")
    @patch("products.views.generate_product_description")
    def test_generated_description_survives_missing_price_references(
        self, mock_desc, mock_price
    ):
        generated_description = (
            "A durable stainless steel bottle designed for everyday hydration."
        )
        mock_desc.return_value = generated_description
        mock_price.side_effect = PriceUnavailableError(
            "Unable to determine a reliable market price. Please enter a selling price manually."
        )
        data = {
            "product_name": "Stainless Steel Bottle",
            "category": "Sports & Fitness",
            "description": "",
            "price": "",
        }

        response = self.client.post(reverse("products:add_product"), data)
        self.assertContains(response, generated_description)
        response = self._confirm_suggested_price(response, data, price="899.00")

        product = Product.objects.get(product_name="Stainless Steel Bottle")
        self.assertTrue(product.is_description_ai_generated)
        self.assertFalse(product.is_price_ai_generated)
        self.assertEqual(product.price, Decimal("899.00"))

    @patch("products.views.predict_product_price_estimate")
    @patch("products.views.generate_product_description")
    def test_add_product_preserves_both_manual_fields(self, mock_desc, mock_price):
        response = self.client.post(
            reverse("products:add_product"),
            {
                "product_name": "Desk Organizer",
                "category": "Furniture",
                "description": "Minimalist bamboo organizer with five spacious compartments.",
                "price": "749.00",
            },
            follow=True,
        )
        product = Product.objects.get(product_name="Desk Organizer")
        self.assertRedirects(
            response, reverse("products:product_detail", args=[product.pk])
        )
        self.assertFalse(product.is_description_ai_generated)
        self.assertFalse(product.is_price_ai_generated)
        self.assertEqual(product.price, Decimal("749.00"))
        self.assertContains(response, "Manually Entered")
        mock_desc.assert_not_called()
        mock_price.assert_not_called()

    @patch("products.views.generate_product_description")
    def test_add_product_handles_unavailable_assistant_gracefully(self, mock_desc):
        mock_desc.side_effect = OllamaConnectionError(
            "Smart assistance is temporarily unavailable."
        )

        response = self.client.post(
            reverse("products:add_product"),
            {
                "product_name": "Bluetooth Speaker",
                "category": "Electronics",
                "description": "",
                "price": "",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(Product.objects.count(), 0)
        self.assertContains(response, "Smart assistance is temporarily unavailable.")
        self._assert_no_technical_leaks(
            response.content.decode("utf-8"), "add_product_error"
        )

    @patch("products.views.predict_product_price_estimate")
    def test_add_product_invalid_ai_price_does_not_save(self, mock_price):
        mock_price.side_effect = OllamaResponseError(
            "We couldn't suggest a valid price for this product."
        )

        response = self.client.post(
            reverse("products:add_product"),
            {
                "product_name": "Table Lamp",
                "category": "Home & Kitchen",
                "description": "Warm LED lamp with adjustable brightness and wooden base.",
                "price": "",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(Product.objects.count(), 0)
        self.assertContains(response, "valid price")

    def test_missing_market_price_requests_manual_price_without_saving(self):
        product_data = {
            "product_name": "Apple iPhone 15",
            "brand": "Apple",
            "model_name": "iPhone 15",
            "category": "Electronics",
            "specifications": "128GB storage",
            "description": "A premium smartphone with a high-resolution display.",
            "price": "",
        }
        response = self.client.post(reverse("products:add_product"), product_data)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(Product.objects.count(), 0)
        self.assertContains(
            response,
            "Unable to determine a reliable market price. Please enter a selling price manually.",
        )

        product_data["price"] = "65000"
        response = self.client.post(reverse("products:add_product"), product_data)
        self.assertEqual(response.status_code, 302)
        product = Product.objects.get(product_name="Apple iPhone 15")
        self.assertEqual(product.price, Decimal("65000.00"))
        self.assertFalse(product.is_price_ai_generated)

    def test_add_product_rejects_negative_price_and_missing_name(self):
        response = self.client.post(
            reverse("products:add_product"),
            {
                "product_name": "",
                "category": "",
                "description": "",
                "price": "-50",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(Product.objects.count(), 0)
        self.assertContains(response, "This field is required.")
        self.assertContains(response, "positive number")

    def test_product_list_search_filter_sort_cards_and_delete(self):
        p1 = Product.objects.create(
            product_name="Leather Wallet",
            category="Accessories",
            description="Slim RFID-blocking genuine leather wallet.",
            price=Decimal("1199.00"),
            is_description_ai_generated=True,
            is_price_ai_generated=False,
        )
        p2 = Product.objects.create(
            product_name="Running Shoes",
            category="Sports & Fitness",
            description="Breathable mesh running shoes with cushioned sole.",
            price=Decimal("3299.00"),
        )
        p3 = Product.objects.create(
            product_name="Notebook Set",
            category="Books & Stationery",
            description="Pack of three dotted hardcover notebooks.",
            price=Decimal("450.00"),
        )

        # Search filter
        list_resp = self.client.get(reverse("products:product_list"), {"q": "Wallet"})
        self.assertContains(list_resp, "Leather Wallet")
        self.assertNotContains(list_resp, "Running Shoes")

        # Sorting: price ascending
        asc_resp = self.client.get(
            reverse("products:product_list"), {"sort": "price_asc"}
        )
        self.assertEqual(list(asc_resp.context["products"]), [p3, p1, p2])

        # Sorting: price descending
        desc_resp = self.client.get(
            reverse("products:product_list"), {"sort": "price_desc"}
        )
        self.assertEqual(list(desc_resp.context["products"]), [p2, p1, p3])

        # Sorting: oldest first
        old_resp = self.client.get(reverse("products:product_list"), {"sort": "oldest"})
        self.assertEqual(list(old_resp.context["products"]), [p1, p2, p3])

        # Card view
        card_resp = self.client.get(
            reverse("products:product_list"), {"view": "cards"}
        )
        self.assertEqual(card_resp.status_code, 200)
        self.assertContains(card_resp, "₹3,299.00")

        # Detail view shows clear non-technical labels and rendered values
        detail_resp = self.client.get(reverse("products:product_detail", args=[p1.pk]))
        self.assertEqual(detail_resp.status_code, 200)
        detail_html = detail_resp.content.decode("utf-8")
        self.assertContains(detail_resp, "Product Enhancement Summary")
        self.assertContains(detail_resp, "AI Generated")
        self.assertContains(detail_resp, "Manually Entered")
        self.assertContains(detail_resp, p1.description)
        self.assertContains(detail_resp, p1.created_at.strftime("%d %B %Y"))
        self.assertNotIn("{{", detail_html)
        self.assertNotIn("}}", detail_html)
        self.assertNotIn("{%", detail_html)
        self.assertNotIn("%}", detail_html)

        # GET delete disallowed
        get_del = self.client.get(reverse("products:delete_product", args=[p1.pk]))
        self.assertEqual(get_del.status_code, 405)

        # POST delete removes item
        post_del = self.client.post(reverse("products:delete_product", args=[p1.pk]))
        self.assertRedirects(post_del, reverse("products:product_list"))
        self.assertFalse(Product.objects.filter(pk=p1.pk).exists())

    def test_product_detail_empty_description_and_no_raw_tags(self):
        product = Product.objects.create(
            product_name="Minimalist Desk Clock",
            category="Home & Kitchen",
            description="",
            price=Decimal("1499.00"),
        )
        response = self.client.get(reverse("products:product_detail", args=[product.pk]))
        self.assertEqual(response.status_code, 200)
        html = response.content.decode("utf-8")
        self.assertContains(response, "No description available.")
        self.assertContains(response, "Minimalist Desk Clock")
        self.assertContains(response, "Home &amp; Kitchen")
        self.assertContains(response, "₹1,499.00")
        self.assertNotIn("{{", html)
        self.assertNotIn("}}", html)
        self.assertNotIn("{%", html)
        self.assertNotIn("%}", html)
