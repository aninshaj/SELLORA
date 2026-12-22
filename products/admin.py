from django.contrib import admin, messages
from django.shortcuts import redirect, render
from django.urls import path

from .models import MarketPriceReference, Product
from .pricing import import_reference_prices_from_csv


@admin.register(Product)
class ProductAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "product_name",
        "category",
        "price",
        "is_description_ai_generated",
        "is_price_ai_generated",
        "price_confidence",
        "created_at",
    )
    list_filter = (
        "category",
        "is_description_ai_generated",
        "is_price_ai_generated",
        "price_confidence",
        "created_at",
    )
    search_fields = ("product_name", "category", "description")
    readonly_fields = ("created_at",)


@admin.register(MarketPriceReference)
class MarketPriceReferenceAdmin(admin.ModelAdmin):
    change_list_template = "admin/products/marketpricereference/change_list.html"
    list_display = (
        "product_name",
        "brand",
        "model_name",
        "category",
        "condition",
        "price",
        "source_note",
        "updated_at",
    )
    list_filter = ("category", "brand", "condition")
    search_fields = ("product_name", "brand", "model_name", "specifications", "source_note")
    ordering = ("category", "brand", "product_name")

    def get_urls(self):
        urls = super().get_urls()
        custom = [
            path(
                "import-csv/",
                self.admin_site.admin_view(self.import_csv_view),
                name="products_marketpricereference_import_csv",
            ),
        ]
        return custom + urls

    def import_csv_view(self, request):
        if request.method == "POST":
            upload = request.FILES.get("csv_file")
            if not upload:
                messages.error(request, "Please select a CSV file to upload.")
            elif not upload.name.lower().endswith(".csv"):
                messages.error(request, "Only .csv files are supported.")
            else:
                created, updated, errors = import_reference_prices_from_csv(upload)
                if created or updated:
                    messages.success(
                        request,
                        f"Imported market references: {created} added, {updated} updated.",
                    )
                for err in errors[:10]:
                    messages.warning(request, err)
                if len(errors) > 10:
                    messages.warning(
                        request,
                        f"...and {len(errors) - 10} more row warning(s).",
                    )
                if (created or updated) and not errors:
                    return redirect("admin:products_marketpricereference_changelist")

        context = {
            **self.admin_site.each_context(request),
            "title": "Import Market Price References (CSV)",
            "opts": self.model._meta,
        }
        return render(
            request,
            "admin/products/marketpricereference/import_csv.html",
            context,
        )
