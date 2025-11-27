import unittest

from menu_extractor_core import validate_menu_items, compare_menu_items


class ValidationTests(unittest.TestCase):
    def test_validate_happy_path(self):
        data = [
            {"name": "Pizza", "price": "12,5", "notes": "tomato"},
            {"name": "Pasta", "price": 10, "notes": ""},
        ]
        validated, errors = validate_menu_items(data)
        self.assertFalse(errors)
        self.assertEqual(validated[0]["price"], 12.5)
        self.assertEqual(validated[1]["price"], 10.0)

    def test_validate_rejects_missing_name(self):
        data = [{"price": 10}]
        validated, errors = validate_menu_items(data)
        self.assertIsNone(validated)
        self.assertTrue(errors)

    def test_compare_detects_price_diff(self):
        expected = [{"name": "Pizza", "price": 10, "notes": ""}]
        actual = [{"name": "Pizza", "price": 11, "notes": ""}]
        ok, errors, warnings = compare_menu_items(expected, actual)
        self.assertFalse(ok)
        self.assertTrue(any("price" in d for d in errors))


if __name__ == "__main__":
    unittest.main()
