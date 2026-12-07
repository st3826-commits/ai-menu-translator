import json
import unittest
from pathlib import Path

from app.menu.translation import assist_menu, recommend_dishes, translate_menu


def menu(menu_id):
    return next(m for m in json.loads((Path(__file__).parents[1] / "app" / "menu" / "all_menus.json").read_text(encoding="utf-8")) if m["menu_id"] == menu_id)


def payload(prompt):
    return json.loads(prompt.split("\n", 2)[2])


class MenuAssistantTests(unittest.TestCase):
    def test_pipeline_preserves_source_and_links_ids(self):
        source = menu("1")
        original = json.dumps(source)

        def fake(prompt):
            data = payload(prompt)
            self.assertEqual(data["target_language"], "English")
            if "preferences" in data:
                return {"recommendations": [{"dish_id": "d1", "reason": "Sample reason"}]}
            return {"dishes": [
                {"dish_id": row["dish_id"], "translated_name": "Sample dish",
                 "translated_description": "Sample description", "general_explanation": "Typical preparation"}
                for row in reversed(data["dishes"])
            ]}

        result = assist_menu(source, "English", generate=fake)
        self.assertEqual(json.dumps(source), original)
        self.assertEqual(result["dishes"][0]["dish_name"], source["dishes"][0]["dish_name"])
        self.assertEqual(result["recommendations"][0]["dish_id"], result["dishes"][0]["dish_id"])
        self.assertIsNone(result["dishes"][0]["price"])
        self.assertFalse(result["dishes"][0]["allergens_verified"])

    def test_same_name_budget_and_unknown_id(self):
        source = menu("10")
        def fake(prompt):
            rows = payload(prompt)["dishes"]
            drinks = [row for row in rows if row["dish_name"] == "Long Black"]
            self.assertEqual([row["price"] for row in drinks], ["3.3"])
            return {"recommendations": [
                {"dish_id": "invented", "reason": "outside menu"},
                {"dish_id": drinks[0]["dish_id"], "reason": "within budget"},
            ]}

        result = recommend_dishes(source, {"budget": "3.3", "currency": "GBP"}, "English", fake)
        self.assertEqual([row["price"] for row in result["recommendations"]], ["3.3"])

    def test_unknown_budget_and_allergens_skip_model(self):
        def fail(_):
            self.fail("Should not ask the model to guess.")

        self.assertEqual(recommend_dishes(
            menu("1"), {"budget": 20, "currency": "USD"}, "English", fail
        )["status"], "no_match")
        self.assertEqual(recommend_dishes(
            menu("10"), {"allergens": ["peanut"]}, "English", fail
        )["status"], "allergens_unverified")

    def test_missing_description_and_dietary_evidence(self):
        source = menu("10")
        source["dishes"] = [source["dishes"][0]]
        translated = translate_menu(source, "English", lambda _: {"dishes": [
            {"dish_id": "d1", "translated_name": "Espresso",
             "translated_description": "invented"}
        ]})
        self.assertIsNone(translated["dishes"][0]["translated_description"])
        result = recommend_dishes(source, {"vegetarian": True}, "English", lambda _: {
            "recommendations": [{"dish_id": "d1", "reason": "Sample reason", "menu_evidence": "vegan"}]
        })
        self.assertEqual(result["status"], "no_match")

    def test_missing_translation_id_fails(self):
        with self.assertRaisesRegex(ValueError, "Missing translation IDs"):
            translate_menu(menu("1"), "English", lambda _: {"dishes": []})


if __name__ == "__main__":
    unittest.main()
