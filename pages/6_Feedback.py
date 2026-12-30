import streamlit as st
import pandas as pd
import os
from datetime import datetime

st.set_page_config(page_title="Feedback", page_icon="💬", layout="wide")

st.markdown("""
<style>
.stApp { background: #0a0a0f; color: #e8e8f0; }
div[data-testid="stSidebar"] { background: #12121a; border-right: 1px solid #2a2a3d; }
.stButton>button { background: #ff6b35 !important; color: white !important; border: none !important; border-radius: 8px !important; font-weight: 600 !important; }
div[data-testid="metric-container"] { background: #12121a; border: 1px solid #2a2a3d; border-radius: 12px; padding: 14px; }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1>💬 Retailer <span style='color:#ff6b35'>Feedback</span></h1>", unsafe_allow_html=True)
st.markdown("<p style='color:#6b6b8a'>Rate the offer suggestions — helps improve the system over time</p>", unsafe_allow_html=True)
st.markdown("---")

FEEDBACK_FILE = 'data/feedback_log.csv'

col1, col2 = st.columns([1.2, 1])

with col1:
    st.markdown("### 📝 Submit Feedback")
    with st.form("feedback_form", clear_on_submit=True):
        customer_id  = st.text_input("Customer ID", placeholder="e.g. CUST_00001")
        offer_given  = st.selectbox("Offer Suggested", [
            "Premium Discount (20%)", "Buy 1 Get 1 Free",
            "Combo Bundle Deal", "Standard Offer (5%)"
        ])
        was_accepted = st.radio("Did customer accept the offer?",
                                ["Yes ✅", "No ❌", "Not yet 🕐"], horizontal=True)
        rating       = st.slider("How useful was this recommendation?", 1, 5, 4)
        comments     = st.text_area("Comments (optional)", placeholder="What worked, what didn't...")
        submitted    = st.form_submit_button("📤 Submit Feedback", type="primary")

    if submitted:
        if not customer_id.strip():
            st.error("Please enter a Customer ID.")
        else:
            row = {
                'Timestamp':   datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'Customer ID': customer_id.strip(),
                'Offer Given': offer_given,
                'Accepted':    was_accepted,
                'Rating':      rating,
                'Comments':    comments
            }
            if os.path.exists(FEEDBACK_FILE):
                existing = pd.read_csv(FEEDBACK_FILE)
                updated  = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
            else:
                updated = pd.DataFrame([row])
            updated.to_csv(FEEDBACK_FILE, index=False)
            st.success("✅ Feedback saved! Thank you.")
            st.balloons()

with col2:
    st.markdown("### 📊 Feedback Summary")
    if os.path.exists(FEEDBACK_FILE):
        fb = pd.read_csv(FEEDBACK_FILE)
        if len(fb) > 0:
            total      = len(fb)
            accepted   = len(fb[fb['Accepted']=='Yes ✅'])
            avg_rating = fb['Rating'].mean()
            accept_pct = accepted/total*100

            m1,m2,m3 = st.columns(3)
            m1.metric("Total Feedback",  total)
            m2.metric("Acceptance Rate", f"{accept_pct:.0f}%")
            m3.metric("Avg Rating",      f"{avg_rating:.1f}/5")

            st.markdown("#### By Offer Type")
            offer_stats = fb.groupby('Offer Given').agg(
                Count=('Rating','count'),
                Avg_Rating=('Rating','mean')
            ).round(2).reset_index()
            st.dataframe(offer_stats, use_container_width=True, hide_index=True)

            st.markdown("#### Recent Submissions")
            recent = fb.tail(5)[['Timestamp','Customer ID','Offer Given','Accepted','Rating']].iloc[::-1]
            st.dataframe(recent, use_container_width=True, hide_index=True)
        else:
            st.info("No feedback yet. Be the first!")
    else:
        st.info("No feedback collected yet.")

    st.markdown("---")
    st.markdown("### 💡 How Feedback Improves the System")
    st.markdown("""
    | Action | Benefit |
    |--------|---------|
    | Mark offer accepted | Confirms ML prediction was correct |
    | Low rating | Identifies segments needing better rules |
    | Comments on combos | Improves basket recommendations |
    | 50+ responses | Enough data to retrain the model |

    > **Tip:** After collecting 50+ feedback entries, re-run the Colab training notebook to improve model accuracy with real-world outcomes.
    """)
