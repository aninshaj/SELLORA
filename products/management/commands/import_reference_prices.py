from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from products.pricing import import_reference_prices_from_csv


class Command(BaseCommand):
    help = "Import or update verified Indian market reference prices from a CSV file."

    def add_arguments(self, parser):
        parser.add_argument(
            "csv_path",
            type=str,
            help="Path to the CSV file containing market price references.",
        )

    def handle(self, *args, **options):
        csv_path = Path(options["csv_path"])
        if not csv_path.exists():
            raise CommandError(f"CSV file not found: {csv_path}")

        with csv_path.open("r", encoding="utf-8-sig") as handle:
            created, updated, errors = import_reference_prices_from_csv(handle)

        self.stdout.write(
            self.style.SUCCESS(
                f"Import complete: {created} created, {updated} updated."
            )
        )
        for err in errors:
            self.stdout.write(self.style.WARNING(err))

