"""Request and response formats for menu endpoints."""
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Dish(BaseModel):
    dish_name: str | None = Field(max_length=2000)
    description: str | None = Field(max_length=10000)
    price: str | None = Field(max_length=100)
    currency: str | None = Field(max_length=20)


class Menu(BaseModel):
    menu_id: str | None = Field(default=None, max_length=200)
    language: str | None = Field(default=None, max_length=200)
    dishes: list[Dish] = Field(min_length=1, max_length=500)


class Preferences(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    budget: Decimal | None = Field(default=None, ge=0, allow_inf_nan=False)
    currency: str | None = Field(default=None, min_length=1, max_length=20)
    vegetarian: bool = False
    avoid_spicy: bool = False
    allergens: list[str] = Field(default_factory=list, max_length=20)
    likes: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("allergens", "likes")
    @classmethod
    def clean_list(cls, values):
        if any(not value.strip() or len(value) > 100 for value in values):
            raise ValueError("List entries must contain 1–100 characters.")
        return [value.strip() for value in values]

    @model_validator(mode="after")
    def budget_needs_currency(self):
        if self.budget is not None and not self.currency:
            raise ValueError("A per-dish budget requires the menu's currency.")
        return self


class AssistRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    menu: Menu
    target_language: str = Field(min_length=1, max_length=100)
    preferences: Preferences = Field(default_factory=Preferences)


class TranslatedDish(Dish):
    dish_id: str
    translated_name: str
    translated_description: str | None
    general_explanation: str | None
    ingredients_verified: bool
    allergens_verified: bool


class Recommendation(Dish):
    dish_id: str
    reason: str
    menu_evidence: str | None = None


class AssistResult(BaseModel):
    menu_id: str | None
    language: str | None
    target_language: str
    dishes: list[TranslatedDish]
    recommendations: list[Recommendation]
    status: Literal["ok", "no_match", "allergens_unverified"]
    allergen_status: str
    allergen_notice: str
