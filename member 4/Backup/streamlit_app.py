"""MenuMate menu translation interface."""
import json
from html import escape

import streamlit as st

from ui_client import APIError, api_request

st.set_page_config(
    page_title="MenuMate | AI Menu Assistant",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700;800&display=swap');

    :root {
      --ink: #20352d;
      --muted: #718078;
      --green: #174638;
      --green-2: #28624e;
      --cream: #f7f3ea;
      --paper: #fffefa;
      --line: #e8e2d7;
      --terra: #bd8058;
      --sage: #e6eee6;
    }
    .stApp {
      background:
        radial-gradient(ellipse at 4% 8%, rgba(218, 229, 215, .38), transparent 28%),
        linear-gradient(180deg, #faf8f2 0%, #f7f4ed 100%);
      color: var(--ink);
    }
    [data-testid="stHeader"] { background: rgba(250,248,242,.88); }
    [data-testid="stToolbar"] { right: 1rem; }
    .block-container { max-width: 1160px; padding-top: 4.6rem; padding-bottom: 4rem; }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    h1, h2, h3, h4 { color: var(--ink); letter-spacing: -.025em; }
    p, label, [data-testid="stMarkdownContainer"] { color: #53645b; }
    footer { visibility: hidden; }

    .topline {
      display:flex; align-items:center; justify-content:space-between;
      padding:.2rem .1rem 1rem; margin-bottom:.75rem;
      border-bottom:1px solid rgba(32,53,45,.10);
    }
    .brand { display:flex; align-items:center; gap:.65rem; color:var(--ink);
      font-weight:800; letter-spacing:.02em; font-size:1.02rem; }
    .brand-mark {
      width:2.35rem; height:2.35rem; display:flex; align-items:center; justify-content:center;
      border-radius:12px; background:var(--green); color:#fff; font-size:1.15rem;
      box-shadow:0 5px 14px rgba(23,70,56,.18);
    }
    .top-tag { color:#718078; font-size:.76rem; letter-spacing:.12em; text-transform:uppercase; font-weight:700; }

    .hero {
      position:relative; overflow:hidden; isolation:isolate;
      display:grid; grid-template-columns:minmax(0,1.15fr) minmax(240px,.85fr);
      gap:1.5rem; align-items:center;
      background:linear-gradient(116deg,#143e32 0%,#205b48 62%,#718366 100%);
      border-radius:26px; padding:1.75rem 2.15rem; color:#fff;
      box-shadow:0 18px 42px rgba(31,65,51,.15);
      margin:.7rem 0 1.8rem;
    }
    .hero:before {
      content:""; position:absolute; z-index:-1; width:360px; height:360px; right:-80px; top:-145px;
      border:1px solid rgba(255,255,255,.20); border-radius:50%;
      box-shadow:0 0 0 34px rgba(255,255,255,.035),0 0 0 70px rgba(255,255,255,.025);
    }
    .hero:after {
      content:""; position:absolute; z-index:-1; width:190px; height:190px; right:9%; bottom:-125px;
      border-radius:50%; background:rgba(214,166,119,.24); filter:blur(2px);
    }
    .hero-copy { max-width:680px; }
    .hero-kicker { color:#d8e7d9; font-size:.72rem; font-weight:800;
      letter-spacing:.2em; text-transform:uppercase; margin-bottom:.9rem; }
    .hero-title { color:#fff; font-family:'Playfair Display',Georgia,serif;
      font-size:clamp(2.15rem,3.8vw,3.35rem); line-height:1.02; font-weight:700;
      letter-spacing:-.035em; }
    .hero-sub { color:#edf3eb; font-size:1.02rem; line-height:1.7;
      max-width:650px; margin-top:1rem; }
    .hero-note { color:#d1e0d4; font-size:.76rem; line-height:1.5; margin-top:.85rem; }
    .hero-art {
      position:relative; width:100%; min-height:255px; align-self:stretch;
      border-radius:18px; overflow:hidden; border:1px solid rgba(224,195,143,.55);
      background:linear-gradient(0deg,rgba(18,43,32,.62),transparent 55%),
        url('https://images.unsplash.com/photo-1473093295043-cdd812d0e601?w=900&q=85&fit=crop') center/cover no-repeat,
        linear-gradient(135deg,#69806a,#263e32);
      box-shadow:0 12px 28px rgba(0,0,0,.16);
    }
    .photo-caption { position:absolute; bottom:1rem; left:1rem; right:1rem;
      color:#fff; font-size:.72rem; letter-spacing:.13em; text-transform:uppercase; }
    .project-name { color:#e4c69a; font-size:.77rem; font-weight:700; margin:.6rem 0; }
    div.stButton > button p, div.stFormSubmitButton > button p, div.stDownloadButton > button p { color:#fff !important; }
    .dish-price { color:#986c43; font-size:1rem; font-weight:800; margin:.5rem 0; }
    .hero-pill {
      display:inline-flex; align-items:center; gap:.45rem; margin-top:.85rem;
      padding:.48rem .8rem; border:1px solid rgba(255,255,255,.22);
      border-radius:999px; color:#f4f5eb; background:rgba(255,255,255,.09);
      font-size:.76rem; font-weight:600;
    }

    .section-head { display:flex; align-items:center; gap:.75rem; margin:2rem 0 .35rem; }
    .section-num { width:2.25rem; height:2.25rem; border-radius:12px;
      background:#e4ede4; color:#225b47; display:flex; align-items:center; justify-content:center;
      font-weight:800; font-size:.95rem; }
    .section-title { font-size:1.42rem; color:var(--ink); font-weight:800; letter-spacing:-.03em; }
    .section-help { color:var(--muted); font-size:.9rem; margin:.1rem 0 1rem 3rem; }
    div[data-testid="stVerticalBlockBorderWrapper"] {
      border:1px solid var(--line); border-radius:18px; background:rgba(255,254,250,.88);
      box-shadow:0 5px 18px rgba(54,62,48,.035);
    }
    div.stButton > button, div.stFormSubmitButton > button, div.stDownloadButton > button {
      background:var(--green-2); color:#fff; border:1px solid var(--green-2);
      border-radius:12px; min-height:2.75rem; padding:.55rem 1.15rem;
      font-weight:700; transition:all .18s ease;
    }
    div.stButton > button:hover, div.stFormSubmitButton > button:hover, div.stDownloadButton > button:hover {
      background:#174638; border-color:#174638; color:#fff; transform:translateY(-1px);
      box-shadow:0 7px 16px rgba(23,70,56,.16);
    }
    div.stButton > button:disabled { opacity:.48; }
    div[data-testid="stFileUploader"] section {
      background:#f7f8f2; border:1.5px dashed #a9bcae; border-radius:15px;
    }
    div[data-testid="stSelectbox"] > div, div[data-testid="stNumberInput"] > div,
    div[data-testid="stTextInput"] > div { border-radius:11px; }
    [data-testid="stAlert"] { border-radius:14px; }
    [data-testid="stExpander"] { border-color:var(--line); border-radius:13px; background:#fffefa; }
    .micro-label { color:#9a765a; font-size:.7rem; font-weight:800; letter-spacing:.16em; text-transform:uppercase; }
    .menu-ready {
      display:flex; align-items:center; gap:.55rem; padding:.8rem 1rem; margin:.9rem 0 1.2rem;
      border-radius:13px; background:#eaf1e8; color:#285540; font-weight:700; font-size:.9rem;
    }
    .dish-card-title { color:#20352d; font-family:'Playfair Display',Georgia,serif;
      font-size:1.25rem; font-weight:700; line-height:1.2; }
    .dish-reason { color:#58675e; font-size:.9rem; line-height:1.6; margin-top:.45rem; }
    .result-intro { padding:1rem 1.15rem; border-left:3px solid #bd8058;
      background:#f4efe5; border-radius:0 12px 12px 0; color:#5b655d; margin:.5rem 0 1rem; }
    .footer-note { text-align:center; color:#8a948c; font-size:.76rem; padding:2.4rem 0 .5rem; }
    @media (max-width: 760px) {
      .hero { grid-template-columns:1fr; padding:1.8rem; }
      .hero-art { display:none; }
      .hero-title { font-size:2.6rem; }
      .block-container { padding-left:1rem; padding-right:1rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="topline">
      <div class="brand"><span class="brand-mark">✳</span><span>MENUMATE</span></div>
      <div class="top-tag">Discover · Understand · Enjoy</div>
    </div>
    <section class="hero">
      <div class="hero-copy">
        <div class="hero-kicker">Your dining companion</div>
        <div class="project-name">AI MENU TRANSLATOR &amp; FOOD ASSISTANT</div>
        <div class="hero-title">Good food starts<br>with understanding.</div>
        <div class="hero-sub">Make every menu easier to explore. Translate unfamiliar dishes, learn what they may contain, and find options that suit your taste.</div>
        <div class="hero-pill">✦ &nbsp; A little more confidence at every table</div>
        <div class="hero-note">AI explanations describe typical dishes. Ingredients and allergens are not verified by the restaurant.</div>
      </div>
      <div class="hero-art" role="img" aria-label="Decorative food photograph"><div class="photo-caption">Explore a world of flavors</div></div>
    </section>
    """,
    unsafe_allow_html=True,
)

def section_heading(number, title, helper):
    st.markdown(
        f'<div class="section-head"><span class="section-num">{number}</span>'
        f'<span class="section-title">{title}</span></div>'
        f'<div class="section-help">{helper}</div>',
        unsafe_allow_html=True,
    )

section_heading("01", "Choose your menu", "Start with a sample menu or upload a photo of a restaurant menu.")
with st.container(border=True):
    source = st.radio("Menu source", ["Sample menu", "Upload image"], horizontal=True)
    if source == "Sample menu":
        try:
            summaries = api_request("GET", "/menus")
            labels = {
                m["menu_id"]: f"Menu {m['menu_id']}  ·  {m['language']}  ·  {m['dish_count']} dishes"
                for m in summaries
            }
            selected = st.selectbox("Available menus", list(labels), format_func=labels.get)
            if st.button("Load sample menu  →", use_container_width=False):
                menu = api_request("GET", f"/menus/{selected}")
                st.session_state["menu"] = menu
                st.session_state.pop("result", None)
                st.session_state["source_label"] = f"Sample menu {selected}"
                st.rerun()
        except APIError as exc:
            st.error(str(exc))
    else:
        st.caption("JPG or PNG · Maximum 10 MiB and 20 million pixels · Recognition uses Gemini.")
        upload = st.file_uploader("Upload a menu image", type=["jpg", "jpeg", "png"])
        if upload is not None:
            st.image(upload, caption="Menu image preview", width=480)
        if st.button("Recognize menu  →", disabled=upload is None):
            try:
                with st.spinner("Reading your menu…"):
                    menu = api_request(
                        "POST", "/recognize",
                        files={"file": (upload.name, upload.getvalue(), upload.type)},
                    )
                st.session_state["menu"] = menu
                st.session_state.pop("result", None)
                st.session_state["source_label"] = upload.name
                st.rerun()
            except APIError as exc:
                st.error(str(exc))

menu = st.session_state.get("menu")
if menu is None:
    st.info("Choose a sample menu or recognize an image to continue. Browsing sample menus does not require an API key; translation does.")
    st.markdown('<div class="footer-note">MENUMATE · Made to make dining a little easier</div>', unsafe_allow_html=True)
    st.stop()

st.markdown(
    f'<div class="menu-ready">✓ &nbsp; Menu ready &nbsp;·&nbsp; {escape(str(st.session_state.get("source_label", menu.get("menu_id"))))} '
    f'&nbsp;·&nbsp; {len(menu["dishes"])} dishes</div>',
    unsafe_allow_html=True,
)
with st.expander("View original menu details", expanded=False):
    st.dataframe(menu["dishes"], hide_index=True, width="stretch")

section_heading("02", "Make it yours", "A few preferences help us find dishes you may enjoy.")
currencies = sorted({d["currency"] for d in menu["dishes"] if d.get("currency")})
with st.container(border=True):
    with st.form("preferences"):
        language = st.selectbox(
            "Translate menu into",
            ["English", "Simplified Chinese", "Spanish", "French", "Japanese", "Korean"],
        )
        left, right = st.columns(2)
        with left:
            st.markdown('<div class="micro-label">Budget</div>', unsafe_allow_html=True)
            use_budget = st.checkbox("Set a maximum price per dish")
            budget = st.number_input("Maximum price per dish (no currency conversion)", min_value=0.0, value=20.0, step=0.5)
            currency = st.selectbox(
                "Currency exactly as printed on the menu", [""] + currencies,
                format_func=lambda value: value or "Select currency",
            )
            st.caption("Budget filtering requires a known price and matching currency. The $ symbol alone does not identify the currency.")
        with right:
            st.markdown('<div class="micro-label">Dietary preferences</div>', unsafe_allow_html=True)
            vegetarian = st.checkbox("Vegetarian")
            avoid_spicy = st.checkbox("Avoid spicy food")
            st.caption("Dietary filters are based on menu text and may not confirm every ingredient.")
        allergens = st.text_input("Allergens to avoid", placeholder="e.g. peanuts, shellfish")
        likes = st.text_input("Foods or flavors you like", placeholder="e.g. chicken, noodles, mild flavors")
        st.caption("If you enter allergens, the system will translate the menu but withhold recommendations because allergen safety cannot be verified.")
        submitted = st.form_submit_button("Translate menu & discover dishes  →", use_container_width=True)

if submitted:
    st.session_state.pop("result", None)
    if use_budget and not currency:
        st.error("Select a currency shown on the menu, or turn off the budget filter.")
    else:
        preferences = {
            "budget": str(budget) if use_budget else None,
            "currency": currency or None,
            "vegetarian": vegetarian,
            "avoid_spicy": avoid_spicy,
            "allergens": [s.strip() for s in allergens.split(",") if s.strip()],
            "likes": [s.strip() for s in likes.split(",") if s.strip()],
        }
        try:
            with st.spinner("Translating your menu and finding suitable dishes…"):
                result = api_request(
                    "POST", "/assist",
                    json={"menu": menu, "target_language": language, "preferences": preferences},
                )
            st.session_state["result"] = result
        except APIError as exc:
            st.error(str(exc))

result = st.session_state.get("result")
if result:
    section_heading("03", "Explore your menu", f"Translated into {escape(str(result['target_language']))}. Submit again to apply changed preferences.")
    st.markdown(
        '<div class="result-intro">Take a look through the translated dishes below. '
        'Recommendations are based on the menu information and preferences you provided.</div>',
        unsafe_allow_html=True,
    )
    st.warning(result["allergen_notice"])
    if result["status"] == "allergens_unverified":
        st.info("Recommendations are withheld because allergen restrictions cannot be verified from the menu.")
    elif result["status"] == "no_match":
        st.info("No dishes match your preferences. You can still browse the translated menu below.")
    else:
        st.markdown('<div class="micro-label">Selected for your preferences</div>', unsafe_allow_html=True)
        translated = {d["dish_id"]: d for d in result["dishes"]}
        cols = st.columns(2)
        for index, item in enumerate(result["recommendations"]):
            dish = translated[item["dish_id"]]
            with cols[index % 2]:
                with st.container(border=True):
                    st.markdown(f'<div class="dish-card-title">{escape(str(dish["translated_name"]))}</div>', unsafe_allow_html=True)
                    price_label = "Price unknown" if dish["price"] is None else f"{dish['price']} {dish['currency'] or '(currency unknown)'}"
                    st.markdown(f'<div class="dish-price">{escape(price_label)}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="dish-reason">{escape(str(item["reason"]))}</div>', unsafe_allow_html=True)
                    if item.get("menu_evidence"):
                        st.caption("From the menu: " + item["menu_evidence"])
    st.markdown('<div class="micro-label" style="margin:1.2rem 0 .5rem">Full translated menu</div>', unsafe_allow_html=True)
    for dish in result["dishes"]:
        price = "Price unknown" if dish["price"] is None else f"{dish['price']} {dish['currency'] or '(currency unknown)'}"
        with st.expander(f"{dish['translated_name']}  ·  {price}"):
            st.write("Original name:", dish["dish_name"])
            if dish["description"]:
                st.write("Original description:", dish["description"])
            if dish["translated_description"]:
                st.write("Translated description:", dish["translated_description"])
            if dish["general_explanation"]:
                st.info("General information (not confirmed by the restaurant): " + dish["general_explanation"])
    st.download_button(
        "Download results as JSON",
        json.dumps(result, ensure_ascii=False, indent=2),
        file_name="menu_results.json",
        mime="application/json",
    )

st.markdown('<div class="footer-note">MENUMATE · Discover something delicious</div>', unsafe_allow_html=True)
