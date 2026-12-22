"""ASGI config for ai_product_assistant project."""

import os
from django.core.asgi import get_asgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "ai_product_assistant.settings")

application = get_asgi_application()

