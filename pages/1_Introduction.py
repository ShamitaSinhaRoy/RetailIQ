import streamlit as st

st.set_page_config(page_title="Introduction", page_icon="🏠", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=DM+Sans:wght@400;500;600&display=swap');
.stApp { background: #0a0a0f; color: #e8e8f0; }
h1,h2,h3 { font-family: 'Syne', sans-serif !important; }
div[data-testid="stSidebar"] { background: #12121a; border-right: 1px solid #2a2a3d; }
div[data-testid="column"] button {
    height: 130px !important; border-radius: 14px !important;
    font-size: 0.9rem !important; font-weight: 700 !important;
    border: 1px solid #2a2a3d !important;
    background: #12121a !important; color: #e8e8f0 !important;
    white-space: pre-line !important; transition: all 0.2s !important;
}
div[data-testid="column"]:nth-child(1) button:hover { border-color: #ff6b35 !important; color: #ff6b35 !important; background: rgba(255,107,53,0.08) !important; }
div[data-testid="column"]:nth-child(2) button:hover { border-color: #7c3aed !important; color: #7c3aed !important; background: rgba(124,58,237,0.08) !important; }
div[data-testid="column"]:nth-child(3) button:hover { border-color: #10b981 !important; color: #10b981 !important; background: rgba(16,185,129,0.08) !important; }
div[data-testid="column"]:nth-child(4) button:hover { border-color: #f59e0b !important; color: #f59e0b !important; background: rgba(245,158,11,0.08) !important; }
div[data-testid="column"]:nth-child(5) button:hover { border-color: #ec4899 !important; color: #ec4899 !important; background: rgba(236,72,153,0.08) !important; }
</style>
""", unsafe_allow_html=True)

# ── Hero ───────────────────────────────────────────────────
st.markdown("""
<div style='padding: 20px 0 10px'>
  <div style='display:inline-block;font-size:0.7rem;letter-spacing:2px;text-transform:uppercase;
              color:#ff6b35;background:rgba(255,107,53,0.08);border:1px solid rgba(255,107,53,0.2);
              padding:6px 14px;border-radius:20px;margin-bottom:20px'>
    🛒 Retail Analytics Platform
  </div>
  <h1 style='font-family:Syne,sans-serif;font-size:3rem;font-weight:800;letter-spacing:-2px;line-height:1.1;margin-bottom:16px'>
    Consumer Behavior<br><span style='color:#ff6b35'>Analysis in Retail</span>
  </h1>
  <p style='font-size:1rem;color:#6b6b8a;max-width:580px;line-height:1.75;margin-bottom:30px'>
    An intelligent retail analytics system that analyzes customer purchase behavior,
    predicts the best personalized offers, and segments customers using RFM analysis —
    powered by Machine Learning.
  </p>
</div>
""", unsafe_allow_html=True)

# ── Stats row ──────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
stats = [
    ("17,049", "Transactions"),
    ("₹", "Revenue Analyzed"),
    ("8", "Product Categories"),
    ("3", "ML Models Compared"),
    ("4", "Offer Types"),
]
colors = ['#ff6b35', '#7c3aed', '#10b981', '#f59e0b', '#ec4899']
for col, (num, label), color in zip([c1,c2,c3,c4,c5], stats, colors):
    with col:
        st.markdown(f"""
        <div style='background:#12121a;border:1px solid #2a2a3d;border-radius:12px;padding:16px;text-align:center'>
            <div style='font-family:Syne,sans-serif;font-size:1.6rem;font-weight:800;color:{color}'>{num}</div>
            <div style='font-size:0.72rem;color:#6b6b8a;margin-top:3px'>{label}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── About section ──────────────────────────────────────────
with st.expander("📖 About this Project", expanded=True):
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        ### What does this system do?
        This project analyzes real ecommerce customer data to:
        - **Predict purchase behavior** using ML classification models
        - **Segment customers** into Champions, Loyal, At Risk and Lost using RFM analysis
        - **Recommend personalized offers** — discounts, BOGO, combos and loyalty rewards
        - **Analyze behavioral patterns** — session duration, pages viewed, returning customers
        - **Compare 3 ML models** — Logistic Regression, Random Forest and XGBoost
        """)
    with col2:
        st.markdown("""
        ### Technologies Used
        | Tool | Purpose |
        |------|---------|
        | Python | Core programming |
        | Pandas / NumPy | Data processing |
        | Scikit-learn | ML models |
        | XGBoost | Advanced classification |
        | SMOTE | Dataset balancing |
        | Streamlit | GUI dashboard |
        | Matplotlib / Seaborn | Visualizations |
        | Google Colab | Model training |
        """)

st.markdown("---")

# ── Divider + Get Started ──────────────────────────────────
st.markdown("""
<div style='text-align:center;margin:10px 0 24px'>
    <span style='font-size:0.75rem;color:#6b6b8a;letter-spacing:2px;text-transform:uppercase'>
    ✦ &nbsp; Let's get started &nbsp; ✦
    </span>
</div>
""", unsafe_allow_html=True)

st.markdown("##### Where would you like to go?")

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    if st.button("📊\n\nSales Analysis\n\nRevenue, trends\n& category insights"):
        st.switch_page("pages/2_Sales_Analysis.py")

with col2:
    if st.button("🎯\n\nSmart Offers\n\nML offer predictions\nper customer"):
        st.switch_page("pages/3_Smart_Offers.py")

with col3:
    if st.button("👥\n\nRFM Segments\n\nChampion, Loyal,\nAt Risk, Lost"):
        st.switch_page("pages/4_RFM_Segments.py")

with col4:
    if st.button("🤖\n\nModel Performance\n\nAccuracy, ROC,\nConfusion Matrix"):
        st.switch_page("pages/5_Model_Performance.py")

with col5:
    if st.button("💬\n\nFeedback\n\nRate the offer\nsuggestions"):
        st.switch_page("pages/6_Feedback.py")
