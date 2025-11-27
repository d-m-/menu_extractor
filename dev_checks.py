"""
Quick offline checks for validation and comparison helpers.
Run: python dev_checks.py
"""

from menu_extractor_core import validate_menu_items, compare_menu_items


def run():
    sample = [
        {"name": "Pizza Margherita", "price": 10.5, "notes": "tomato, mozzarella"},
        {"name": "Pasta Carbonara", "price": "12,0", "notes": "egg, pancetta"},
    ]

    validated, errors = validate_menu_items(sample)
    assert errors == [], f"Validation failed: {errors}"
    assert validated and validated[1]["price"] == 12.0

    # Comparison: equal data
    ok, errors, warnings = compare_menu_items(sample, sample)
    assert ok and not errors

    # Comparison: price diff
    mutated = sample.copy()
    mutated[0] = {**mutated[0], "price": 11.0}
    ok, errors, warnings = compare_menu_items(sample, mutated)
    assert not ok and errors

    print("dev_checks: all good")


if __name__ == "__main__":
    run()
