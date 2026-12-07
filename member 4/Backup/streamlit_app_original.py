"""Menu upload, preferences, and results page."""
import json

import streamlit as st

from ui_client import APIError, api_request

st.set_page_config(page_title="Menu Translator", page_icon="🍽️", layout="wide")
st.title("AI Menu Translator & Food Assistant")
st.write("Read a menu in your language and explore dishes that fit your preferences.")
st.caption("AI explanations describe typical dishes. Ingredients and allergens are not verified.")

st.subheader("1. Choose a menu")
source = st.radio("Menu source", ["Sample menu", "Upload image"], horizontal=True)
if source == "Sample menu":
    try:
        summaries = api_request("GET", "/menus")
        labels = {m["menu_id"]: f"Menu {m['menu_id']} · {m['language']} · {m['dish_count']} items" for m in summaries}
        selected = st.selectbox("Available menus", list(labels), format_func=labels.get)
        if st.button("Load sample menu"):
            menu = api_request("GET", f"/menus/{selected}")
            st.session_state["menu"] = menu
            st.session_state.pop("result", None)
            st.session_state["source_label"] = f"Sample menu {selected}"
    except APIError as exc:
        st.error(str(exc))
else:
    st.caption("JPEG or PNG, at most 10 MiB and 20 million pixels. Recognition uses Gemini.")
    upload = st.file_uploader("Menu image", type=["jpg", "jpeg", "png"])
    if upload is not None:
        st.image(upload, caption="Selected image", width=480)
    if st.button("Recognize menu", disabled=upload is None):
        try:
            with st.spinner("Reading the menu…"):
                menu = api_request("POST", "/recognize", files={"file": (upload.name, upload.getvalue(), upload.type)})
            st.session_state["menu"] = menu
            st.session_state.pop("result", None)
            st.session_state["source_label"] = upload.name
        except APIError as exc:
            st.error(str(exc))

menu = st.session_state.get("menu")
if menu is None:
    st.info("Load a sample or recognize an image to continue. Sample browsing does not require an API key; translation does.")
    st.stop()

st.success(f"Active menu: {st.session_state.get('source_label', menu.get('menu_id'))} · {len(menu['dishes'])} items")
with st.expander("Original menu", expanded=False):
    st.dataframe(menu["dishes"], hide_index=True, width="stretch")

st.subheader("2. Set your preferences")
currencies = sorted({d["currency"] for d in menu["dishes"] if d.get("currency")})
with st.form("preferences"):
    language = st.selectbox("Translate into", ["English", "Simplified Chinese", "Spanish", "French", "Japanese", "Korean"])
    use_budget = st.checkbox("Set a maximum price per dish")
    budget = st.number_input("Maximum price per dish (no currency conversion)", min_value=0.0, value=20.0, step=0.5)
    currency = st.selectbox("Currency exactly as printed on this menu", [""] + currencies,
                            format_func=lambda value: value or "Select currency")
    st.caption("Budget filtering needs a known price and matching currency. The '$' symbol alone does not identify the currency.")
    vegetarian = st.checkbox("Vegetarian (based on menu text)")
    avoid_spicy = st.checkbox("Avoid spicy food (based on menu text)")
    allergens = st.text_input("Allergens to avoid (comma separated)")
    likes = st.text_input("Foods or flavors you like (comma separated)")
    st.caption("If you enter allergens, we will translate the menu but skip recommendations. Please check ingredients with the restaurant.")
    submitted = st.form_submit_button("Translate & recommend")

if submitted:
    st.session_state.pop("result", None)
    if use_budget and not currency:
        st.error("Select a currency shown on the menu, or turn off the budget filter.")
    else:
        preferences = {
            "budget": str(budget) if use_budget else None, "currency": currency or None,
            "vegetarian": vegetarian, "avoid_spicy": avoid_spicy,
            "allergens": [s.strip() for s in allergens.split(",") if s.strip()],
            "likes": [s.strip() for s in likes.split(",") if s.strip()],
        }
        try:
            with st.spinner("Translating and finding suitable dishes…"):
                result = api_request("POST", "/assist", json={"menu": menu, "target_language": language, "preferences": preferences})
            st.session_state["result"] = result
        except APIError as exc:
            st.error(str(exc))

result = st.session_state.get("result")
if result:
    st.subheader("3. Explore your menu")
    st.caption(f"Results in {result['target_language']}. Submit again to apply changed preferences.")
    st.warning(result["allergen_notice"])
    if result["status"] == "allergens_unverified":
        st.info("Recommendations withheld: allergen restrictions cannot be verified from the menu.")
    elif result["status"] == "no_match":
        st.info("No dishes match your preferences. You can still view the translations below.")
    else:
        st.write("Recommended dishes")
        translated = {d["dish_id"]: d for d in result["dishes"]}
        for item in result["recommendations"]:
            dish = translated[item["dish_id"]]
            st.markdown(f"**{dish['translated_name']}**")
            st.write(item["reason"])
            if item.get("menu_evidence"):
                st.caption("Menu evidence: " + item["menu_evidence"])
    for dish in result["dishes"]:
        price = "Price unknown" if dish["price"] is None else f"{dish['price']} {dish['currency'] or '(currency unknown)'}"
        with st.expander(f"{dish['translated_name']} · {price}"):
            st.write("Original name:", dish["dish_name"])
            if dish["description"]:
                st.write("Original description:", dish["description"])
            if dish["translated_description"]:
                st.write("Translated description:", dish["translated_description"])
            if dish["general_explanation"]:
                st.info("General information (not confirmed by the restaurant): " + dish["general_explanation"])
    st.download_button("Download results as JSON", json.dumps(result, ensure_ascii=False, indent=2),
                       file_name="menu_results.json", mime="application/json")
