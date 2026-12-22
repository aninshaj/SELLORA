from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

from django import template

register = template.Library()


@register.filter(name="inr")
def format_inr(value) -> str:
    """
    Format a numeric value using Indian Rupee numbering format (e.g. ₹1,25,000.00).
    """
    if value is None or value == "":
        return "—"
    try:
        amount = Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    except (InvalidOperation, ValueError, TypeError):
        return f"₹{value}"

    sign = "-" if amount < 0 else ""
    abs_amount = abs(amount)
    integer_part, decimal_part = f"{abs_amount:.2f}".split(".")

    if len(integer_part) <= 3:
        formatted_int = integer_part
    else:
        last_three = integer_part[-3:]
        remaining = integer_part[:-3]
        groups = []
        while len(remaining) > 2:
            groups.insert(0, remaining[-2:])
            remaining = remaining[:-2]
        if remaining:
            groups.insert(0, remaining)
        formatted_int = ",".join(groups) + "," + last_three

    return f"{sign}₹{formatted_int}.{decimal_part}"

