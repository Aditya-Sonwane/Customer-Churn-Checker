import json

import joblib
import streamlit as st

import train
from src.model import METRICS_PATH, MODEL_PATH, MODEL_VERSION, predict_customer, risk_band

st.set_page_config(page_title="Customer Churn Checker", page_icon="🏦", layout="centered")

st.markdown("""
<style>
.card{border-radius:14px;padding:1.5rem 1.8rem;margin:1.2rem 0 .6rem 0;color:#fff}
.card.lower{background:linear-gradient(135deg,#047857,#34d399)}
.card.moderate{background:linear-gradient(135deg,#b45309,#fbbf24)}
.card.higher{background:linear-gradient(135deg,#991b1b,#f87171)}
.card .big{font-size:2.6rem;font-weight:700;line-height:1.15}
.card .sub{opacity:.95}
.note{color:#667;font-size:.88rem}
</style>
""", unsafe_allow_html=True)


def is_current():
    """True only if the saved model and metrics were produced by this version of the code."""
    try:
        return (MODEL_PATH.exists()
                and json.loads(METRICS_PATH.read_text()).get("version") == MODEL_VERSION)
    except (OSError, ValueError):
        return False


@st.cache_resource
def get_model():
    if not is_current():
        with st.spinner("Getting things ready for the first time (about a minute)..."):
            train.main()
    return joblib.load(MODEL_PATH)


@st.cache_data
def get_info():
    return json.loads(METRICS_PATH.read_text())


model, info = get_model(), get_info()
stats = info["feature_stats"]

st.title("🏦 Customer Churn Checker")
st.write("Enter a bank customer's details to see how likely they are to leave the bank.")

with st.form("form"):
    c1, c2 = st.columns(2)
    age = c1.number_input("Age (years)", 18, 100, int(stats["age"]["median"]), 1)
    gender = c2.selectbox("Gender", ["Female", "Male"])
    country = c1.selectbox("Country", ["France", "Germany", "Spain"])
    credit = c2.number_input("Credit score", 300, 900, int(stats["credit_score"]["median"]), 10,
                             help="Typical scores in the data run from 350 to 850.")
    balance = c1.number_input("Account balance (€)", 0.0, 500000.0, 0.0, 1000.0, format="%.0f",
                              help="Use 0 if the customer has no balance.")
    products = c2.selectbox("Number of bank products", [1, 2, 3, 4],
                            help="Accounts, cards, loans and similar products held with the bank.")
    active = st.radio("Active member?", ["Yes", "No"], horizontal=True,
                      help="Whether the customer regularly uses their account.")
    go = st.form_submit_button("Check churn risk", type="primary")

if go:
    out = [name for name, v, k in (("age", age, "age"), ("credit score", credit, "credit_score"),
                                    ("balance", balance, "balance"))
           if not stats[k]["min"] <= v <= stats[k]["max"]]
    if out:
        st.warning("These values are outside the range of the customers the model has seen ("
                   + ", ".join(out) + "), so the result is less reliable.")
    p, left, k = predict_customer(model, {
        "age": age, "credit_score": credit, "balance": balance, "products": products,
        "country": country.lower(), "gender": gender.lower(), "active_member": int(active == "Yes")})
    band = risk_band(p)
    title, text = {
        "lower": ("Lower risk", "This customer looks like those who usually stay."),
        "moderate": ("Moderate risk", "This customer shares some traits with customers who left."),
        "higher": ("Higher risk", "This customer looks like many who left. A retention call may help."),
    }[band]
    st.markdown(f'<div class="card {band}"><div class="sub">{title}</div>'
                f'<div class="big">{p * 100:.0f}% chance of leaving</div>'
                f'<div class="sub">{text}</div></div>', unsafe_allow_html=True)
    st.write(f"Of the {k} most similar past customers, **{left}** left the bank.")
    st.markdown(f'<p class="note">Based on {info["rows"]:,} past customers, of whom '
                f'{info["churn_rate"] * 100:.0f}% left. An estimate to prioritise follow-up, '
                f'not a certainty about any one person.</p>', unsafe_allow_html=True)
