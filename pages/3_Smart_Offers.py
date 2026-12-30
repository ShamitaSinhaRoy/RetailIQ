import streamlit as st
import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Smart Offers", page_icon="🎯", layout="wide")

st.markdown("""
<style>
.stApp { background: #0a0a0f; color: #e8e8f0; }
div[data-testid="stSidebar"] { background: #12121a; border-right: 1px solid #2a2a3d; }
.stButton>button { background: #ff6b35 !important; color: white !important; border: none !important; border-radius: 8px !important; font-weight: 600 !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1>🎯 Smart Offer <span style='color:#ff6b35'>Predictor</span></h1>", unsafe_allow_html=True)
st.markdown("<p style='color:#6b6b8a'>Select a customer or enter details to get AI-powered personalized offers</p>", unsafe_allow_html=True)
st.markdown("---")

# ── Load Model ─────────────────────────────────────────────
@st.cache_resource
def load_models():
    model     = pickle.load(open('model/offer_model.pkl',    'rb'))
    scaler    = pickle.load(open('model/scaler.pkl',         'rb'))
    le_gender = pickle.load(open('model/le_gender.pkl',      'rb'))
    le_cat    = pickle.load(open('model/le_category.pkl',    'rb'))
    le_offer  = pickle.load(open('model/le_offer.pkl',       'rb'))
    return model, scaler, le_gender, le_cat, le_offer

@st.cache_data
def load_data():
    df = pd.read_csv('data/retail_sales_dataset.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    df['Month'] = df['Date'].dt.month
    df['DayOfWeek'] = df['Date'].dt.dayofweek
    df['Is_Returning_Customer'] = df['Is_Returning_Customer'].astype(str).str.strip().str.lower().map({'true':1,'false':0,'1':1,'0':0}).fillna(0).astype(int)
    drop_cols = ['City','Payment_Method','Device_Type','Delivery_Time_Days']
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)
    return df

@st.cache_data
def load_rfm():
    try:    return pd.read_csv('model/rfm_segments.csv')
    except: return None

@st.cache_data
def load_basket():
    try:    return pd.read_csv('model/market_basket.csv')
    except: return None

try:
    model, scaler, le_gender, le_cat, le_offer = load_models()
    model_loaded = True
    st.success("✅ ML Model loaded!")
except:
    model_loaded = False
    st.warning("⚠️ Model files not found. Run COLAB_TRAINING.py first and place .pkl files in `model/` folder.")

try:
    df = load_data()
    data_loaded = True
except:
    data_loaded = False
    st.error("❌ Dataset not found.")
    st.stop()

rfm    = load_rfm()
basket = load_basket()

# ── Offer details ──────────────────────────────────────────
OFFERS = {
    'Premium Discount': {
        'icon':'⭐','color':'#f59e0b',
        'title':'20% Premium Discount',
        'desc':'High-value customer. Apply 20% off on next purchase above ₹1,500.',
        'coupon':'PREM20'
    },
    'Buy 1 Get 1': {
        'icon':'🎁','color':'#7c3aed',
        'title':'Buy 1 Get 1 Free',
        'desc':'Bulk buyer detected. Free unit on the same product category.',
        'coupon':'BOGO2024'
    },
    'Combo Deal': {
        'icon':'🔗','color':'#10b981',
        'title':'Combo Bundle — 15% Off',
        'desc':'Discount detected on past purchase. Suggest a complementary bundle.',
        'coupon':'COMBO15'
    },
    'Standard Offer': {
        'icon':'🏷️','color':'#6b6b8a',
        'title':'5% Welcome Discount',
        'desc':'New or infrequent customer. Encourage next purchase.',
        'coupon':'WELCOME5'
    }
}

# ── Tabs ───────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🔍 Lookup by Customer ID", "✏️ Manual Entry"])

with tab1:
    if data_loaded:
        col1, col2 = st.columns([2,1])
        with col1:
            customer_ids = sorted(df['Customer_ID'].unique().tolist())
            selected_id  = st.selectbox("Select Customer ID", customer_ids)
        with col2:
            st.markdown("<br>", unsafe_allow_html=True)
            predict_btn = st.button("🎯 Generate Offers", type="primary")

        cust_data = df[df['Customer_ID'] == selected_id]

        if len(cust_data) > 0:
            latest = cust_data.sort_values('Date').iloc[-1]
            fav_cat = cust_data['Product_Category'].mode()[0]

            # Profile + History
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### 👤 Customer Profile")
                total_spent  = cust_data['Total_Amount'].sum()
                total_orders = len(cust_data)
                avg_session  = cust_data['Session_Duration_Minutes'].mean()
                avg_pages    = cust_data['Pages_Viewed'].mean()
                returning    = "Yes ✅" if latest['Is_Returning_Customer'] else "No"

                st.markdown(f"""
                | Field | Value |
                |-------|-------|
                | Customer ID | `{selected_id}` |
                | Age | {latest['Age']} |
                | Gender | {latest['Gender']} |
                | Orders | {total_orders} |
                | Total Spent | ₹{total_spent:,.0f} |
                | Favourite Category | {fav_cat} |
                | Avg Session | {avg_session:.0f} mins |
                | Avg Pages Viewed | {avg_pages:.0f} |
                | Returning Customer | {returning} |
                | Last Purchase | {cust_data['Date'].max().strftime('%d %b %Y')} |
                """)

            with col2:
                st.markdown("#### 🛒 Purchase History")
                history = cust_data[['Date','Product_Category','Quantity','Unit_Price','Total_Amount','Session_Duration_Minutes']].sort_values('Date', ascending=False).head(6)
                history['Date'] = history['Date'].dt.strftime('%d %b %Y')
                history.columns = ['Date','Category','Qty','Unit Price','Total','Session(min)']
                st.dataframe(history, use_container_width=True, hide_index=True)

            # RFM info
            if rfm is not None:
                cust_rfm = rfm[rfm['Customer_ID'] == selected_id]
                if len(cust_rfm) > 0:
                    r = cust_rfm.iloc[0]
                    st.markdown("#### 📊 RFM Profile")
                    r1,r2,r3,r4 = st.columns(4)
                    seg_colors = {'Champion':'🏆','Loyal':'💜','At Risk':'⚠️','Lost':'🔴'}
                    r1.metric("Segment",    f"{seg_colors.get(r['Segment'],'')} {r['Segment']}")
                    r2.metric("Recency",    f"{int(r['Recency'])} days ago")
                    r3.metric("Frequency",  f"{int(r['Frequency'])} orders")
                    r4.metric("Monetary",   f"₹{r['Monetary']:,.0f}")

            # Predict
            if predict_btn and model_loaded:
                try:
                    gender_enc  = le_gender.transform([latest['Gender']])[0]
                    cat_enc     = le_cat.transform([fav_cat])[0] if fav_cat in le_cat.classes_ else 0
                    discount_ratio = cust_data['Discount_Amount'].sum() / (total_spent + 1)
                    price_per_page = total_spent / (avg_pages + 1)
                    spend_per_min  = total_spent / (avg_session + 1)

                    X = scaler.transform([[
                        latest['Age'], latest['Quantity'], latest['Unit_Price'],
                        total_spent, avg_session, avg_pages,
                        int(latest['Is_Returning_Customer']), discount_ratio,
                        price_per_page, spend_per_min,
                        gender_enc, cat_enc,
                        latest['Month'] if hasattr(latest, 'Month') else latest['Date'].month,
                        latest['Date'].dayofweek
                    ]])

                    pred_enc   = model.predict(X)[0]
                    proba      = model.predict_proba(X)[0]
                    pred_offer = le_offer.inverse_transform([pred_enc])[0]
                    confidence = proba.max() * 100

                    st.markdown("---")
                    st.markdown("### 🎁 Recommended Offers")

                    details = OFFERS.get(pred_offer, OFFERS['Standard Offer'])

                    # Primary offer
                    st.markdown(f"""
                    <div style='background:#12121a;border:2px solid {details["color"]};border-radius:14px;padding:22px;margin-bottom:16px'>
                        <div style='font-size:0.68rem;color:{details["color"]};text-transform:uppercase;letter-spacing:2px;margin-bottom:6px'>
                            {details["icon"]} Primary Offer — ML Predicted · Confidence: {confidence:.1f}%
                        </div>
                        <div style='font-size:1.3rem;font-weight:700;margin-bottom:8px'>{details["title"]}</div>
                        <div style='color:#6b6b8a;margin-bottom:12px'>{details["desc"]}</div>
                        <div style='background:#1a1a26;border-radius:8px;padding:10px 16px;display:inline-block;
                                    font-family:monospace;color:{details["color"]};font-weight:700;letter-spacing:3px'>
                            🎟️ {details["coupon"]}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    # All offer probabilities
                    st.markdown("#### 📊 Offer Probability Breakdown")
                    prob_cols = st.columns(len(le_offer.classes_))
                    for col, cls, prob in zip(prob_cols, le_offer.classes_, proba):
                        with col:
                            st.metric(cls, f"{prob*100:.1f}%")

                    # Market basket combos
                    if basket is not None:
                        combos = basket[(basket['Product_A']==fav_cat) | (basket['Product_B']==fav_cat)].head(3)
                        if len(combos) > 0:
                            st.markdown("#### 🛒 Combo Recommendations (Market Basket)")
                            for _, row in combos.iterrows():
                                other = row['Product_B'] if row['Product_A']==fav_cat else row['Product_A']
                                st.markdown(f"""
                                <div style='background:#12121a;border:1px solid rgba(16,185,129,0.3);border-radius:10px;
                                            padding:14px;margin-bottom:8px;display:flex;align-items:center;gap:12px'>
                                    <span style='font-size:1.2rem'>🔗</span>
                                    <div>
                                        <div style='font-weight:700'>{fav_cat} + {other}</div>
                                        <div style='font-size:0.75rem;color:#6b6b8a'>
                                            Frequently bought together · {row['Count']} customers
                                        </div>
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)

                    # RFM based bonus
                    if rfm is not None:
                        cust_rfm = rfm[rfm['Customer_ID'] == selected_id]
                        if len(cust_rfm) > 0:
                            segment = cust_rfm.iloc[0]['Segment']
                            st.markdown("#### 🏅 Loyalty Status")
                            if segment == 'Champion':
                                st.success("🏆 Champion Customer! Add ₹500 cashback coupon + early access to new products.")
                            elif segment == 'Loyal':
                                st.info("💜 Loyal Customer. Send exclusive combo deal + ask for referral.")
                            elif segment == 'At Risk':
                                st.warning("⚠️ At Risk! Send 15% win-back discount immediately.")
                            elif segment == 'Lost':
                                st.error("🔴 Lost Customer. Send strong 25% re-engagement offer.")

                    # Discount range calculator
                    st.markdown("---")
                    st.markdown("#### 💰 Discount & Savings Calculator")
                    dc1, dc2 = st.columns(2)
                    with dc1:
                        budget = st.number_input("Customer's Shopping Budget (₹)", min_value=100, max_value=100000, value=int(total_spent/max(total_orders,1)))
                    with dc2:
                        disc_pct = st.slider("Discount %", 0, 50, 10)

                    savings = budget * disc_pct / 100
                    final   = budget - savings
                    sc1, sc2, sc3 = st.columns(3)
                    sc1.metric("Original Price",  f"₹{budget:,.0f}")
                    sc2.metric("You Save",        f"₹{savings:,.0f}")
                    sc3.metric("Final Price",     f"₹{final:,.0f}")

                except Exception as e:
                    st.error(f"Prediction error: {e}")

with tab2:
    st.markdown("#### Enter Customer Details Manually")
    c1,c2,c3 = st.columns(3)
    with c1:
        m_age      = st.number_input("Age", 18, 80, 30)
        m_gender   = st.selectbox("Gender", ["Male","Female","Other"])
        m_returning = st.selectbox("Returning Customer?", ["Yes","No"])
    with c2:
        m_qty      = st.number_input("Quantity", 1, 20, 2)
        m_price    = st.number_input("Unit Price (₹)", 10, 50000, 500)
        m_session  = st.number_input("Session Duration (mins)", 1, 60, 15)
    with c3:
        m_category = st.selectbox("Product Category", ["Electronics","Fashion","Beauty","Food","Sports","Books","Toys","Home & Garden"])
        m_total    = st.number_input("Total Amount (₹)", 10, 100000, 1000)
        m_pages    = st.number_input("Pages Viewed", 1, 20, 8)

    if model_loaded and st.button("🎯 Predict Best Offer", type="primary"):
        try:
            gender_enc = le_gender.transform([m_gender])[0]
            cat_enc    = le_cat.transform([m_category])[0] if m_category in le_cat.classes_ else 0
            ret        = 1 if m_returning == "Yes" else 0
            disc_ratio = 0.0
            ppp        = m_total / (m_pages + 1)
            spm        = m_total / (m_session + 1)

            X = scaler.transform([[m_age, m_qty, m_price, m_total, m_session, m_pages,
                                    ret, disc_ratio, ppp, spm, gender_enc, cat_enc, 6, 2]])
            pred_enc   = model.predict(X)[0]
            proba      = model.predict_proba(X)[0]
            pred_offer = le_offer.inverse_transform([pred_enc])[0]
            confidence = proba.max() * 100

            details = OFFERS.get(pred_offer, OFFERS['Standard Offer'])
            st.markdown("---")
            st.markdown(f"### {details['icon']} Recommended: **{details['title']}**")
            st.markdown(f"**Confidence:** `{confidence:.1f}%`")
            st.info(details['desc'])
            st.code(f"Coupon Code: {details['coupon']}", language="text")

            # Discount calculator
            st.markdown("#### 💰 Savings Calculator")
            savings = m_total * (proba.max() * 20) / 100
            col1, col2, col3 = st.columns(3)
            col1.metric("Budget",   f"₹{m_total:,.0f}")
            col2.metric("Est. Discount", f"{proba.max()*20:.1f}%")
            col3.metric("You Save", f"₹{savings:,.0f}")

            # Market basket
            if basket is not None:
                combos = basket[(basket['Product_A']==m_category) | (basket['Product_B']==m_category)].head(2)
                if len(combos) > 0:
                    st.markdown("**🛒 Combo Suggestions:**")
                    for _, row in combos.iterrows():
                        other = row['Product_B'] if row['Product_A']==m_category else row['Product_A']
                        st.markdown(f"- 🔗 **{m_category} + {other}** → frequently bought together")

        except Exception as e:
            st.error(f"Prediction error: {e}")
