import streamlit as st
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="RFM Segments", page_icon="👥", layout="wide")

st.markdown("""
<style>
.stApp { background: #0a0a0f; color: #e8e8f0; }
div[data-testid="stSidebar"] { background: #12121a; border-right: 1px solid #2a2a3d; }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1>👥 RFM Customer <span style='color:#ff6b35'>Segments</span></h1>", unsafe_allow_html=True)
st.markdown("<p style='color:#6b6b8a'>Customers scored on Recency, Frequency & Monetary value — 4 segments</p>", unsafe_allow_html=True)
st.markdown("---")

st.markdown("""
### 📖 What is RFM?
| Letter | Meaning | Description |
|--------|---------|-------------|
| **R** | Recency | How recently did the customer buy? Lower days = better |
| **F** | Frequency | How many times did they buy? Higher = better |
| **M** | Monetary | How much did they spend? Higher = better |
Each customer scores 1–4 on each dimension. Combined = Segment.
""")
st.markdown("---")

# Load RFM
try:
    rfm = pd.read_csv('model/rfm_segments.csv')
    st.success(f"✅ {len(rfm):,} customers segmented")
except:
    st.warning("⚠️ `model/rfm_segments.csv` not found. Run Colab training first.")
    st.stop()

seg_colors = {'Champion':'#ff6b35','Loyal':'#7c3aed','At Risk':'#f59e0b','Lost':'#6b6b8a'}
seg_icons  = {'Champion':'🏆','Loyal':'💜','At Risk':'⚠️','Lost':'🔴'}
seg_counts = rfm['Segment'].value_counts()

# Segment cards
c1,c2,c3,c4 = st.columns(4)
for col, seg in zip([c1,c2,c3,c4], ['Champion','Loyal','At Risk','Lost']):
    count = seg_counts.get(seg, 0)
    pct   = count/len(rfm)*100
    with col:
        st.markdown(f"""
        <div style='background:#12121a;border:1px solid {seg_colors[seg]}44;
                    border-top:3px solid {seg_colors[seg]};border-radius:12px;
                    padding:18px;text-align:center'>
            <div style='font-size:1.5rem'>{seg_icons[seg]}</div>
            <div style='font-family:Syne,sans-serif;font-size:1.8rem;font-weight:800;color:{seg_colors[seg]}'>{count:,}</div>
            <div style='font-weight:600;margin-bottom:3px'>{seg}</div>
            <div style='font-size:0.72rem;color:#6b6b8a'>{pct:.1f}% of customers</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

plt.rcParams.update({
    'figure.facecolor':'#12121a','axes.facecolor':'#12121a',
    'axes.edgecolor':'#2a2a3d','text.color':'#e8e8f0',
    'axes.labelcolor':'#6b6b8a','xtick.color':'#6b6b8a','ytick.color':'#6b6b8a'
})

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### Segment Distribution")
    fig, ax = plt.subplots(figsize=(5,5))
    colors = [seg_colors.get(s,'#6b6b8a') for s in seg_counts.index]
    wedges, texts, autotexts = ax.pie(
        seg_counts.values, labels=seg_counts.index,
        autopct='%1.0f%%', colors=colors, startangle=90,
        wedgeprops=dict(edgecolor='#0a0a0f', linewidth=2)
    )
    for t in texts+autotexts: t.set_color('#e8e8f0')
    plt.tight_layout()
    st.pyplot(fig); plt.close()

with col2:
    st.markdown("#### Avg Monetary Value by Segment")
    seg_mon = rfm.groupby('Segment')['Monetary'].mean().sort_values()
    fig, ax = plt.subplots(figsize=(5,4))
    bar_colors = [seg_colors.get(s,'#6b6b8a') for s in seg_mon.index]
    ax.barh(seg_mon.index, seg_mon.values, color=bar_colors, edgecolor='none', height=0.5)
    ax.spines[:].set_visible(False)
    for i, val in enumerate(seg_mon.values):
        ax.text(val+50, i, f'₹{val:,.0f}', va='center', fontsize=9)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

# Strategy
st.markdown("---")
st.markdown("### 🗺️ Strategy per Segment")
strategies = {
    'Champion': ('#ff6b35','🏆','Reward with VIP loyalty coupons, cashback and early access. These are your highest value customers — treat them specially.'),
    'Loyal':    ('#7c3aed','💜','Send exclusive combo deals and upsell to premium products. Ask for referrals — they trust your brand.'),
    'At Risk':  ('#f59e0b','⚠️','Act immediately! Send a 15–20% win-back discount. Personal message works best. Time is critical.'),
    'Lost':     ('#6b6b8a','🔴','Send strong 25%+ re-engagement offer. If no response in 30 days, pause marketing spend on these accounts.'),
}
sc1, sc2 = st.columns(2)
for i, (seg, (color, icon, strategy)) in enumerate(strategies.items()):
    col = sc1 if i%2==0 else sc2
    with col:
        st.markdown(f"""
        <div style='background:#12121a;border-left:4px solid {color};border-radius:0 10px 10px 0;
                    padding:16px;margin-bottom:12px'>
            <div style='font-size:0.95rem;font-weight:700;margin-bottom:6px'>{icon} {seg}</div>
            <div style='font-size:0.8rem;color:#6b6b8a'>{strategy}</div>
        </div>
        """, unsafe_allow_html=True)

# Full table
st.markdown("---")
st.markdown("### 📋 Full Customer RFM Table")
seg_filter = st.multiselect("Filter by Segment", ['Champion','Loyal','At Risk','Lost'],
                             default=['Champion','Loyal','At Risk','Lost'])
filtered = rfm[rfm['Segment'].isin(seg_filter)].sort_values('Monetary', ascending=False)
st.dataframe(filtered.reset_index(drop=True), use_container_width=True)
st.caption(f"Showing {len(filtered):,} customers")

# ── Customer Lookup ────────────────────────────────────────
st.markdown("---")
st.markdown("### 🔍 Customer Segment Lookup")
st.markdown("Click on any customer to find out their segment!")

col1, col2 = st.columns([2,1])
with col1:
    selected_cust = st.selectbox("Select Customer ID", sorted(rfm['Customer_ID'].unique().tolist()))
with col2:
    st.markdown("<br>", unsafe_allow_html=True)
    lookup_btn = st.button("🔍 Find Segment", type="primary")

if lookup_btn or selected_cust:
    cust_rfm = rfm[rfm['Customer_ID'] == selected_cust]
    if len(cust_rfm) > 0:
        r = cust_rfm.iloc[0]
        seg = r['Segment']
        seg_color = seg_colors.get(seg, '#6b6b8a')
        seg_icon  = seg_icons.get(seg, '👤')

        st.markdown(f"""
        <div style='background:#12121a;border:2px solid {seg_color};border-radius:14px;padding:24px;margin-top:12px'>
            <div style='font-size:0.7rem;color:{seg_color};text-transform:uppercase;letter-spacing:2px;margin-bottom:8px'>
                Customer Segment Result
            </div>
            <div style='font-size:2rem;font-weight:800;color:{seg_color};font-family:Syne,sans-serif;margin-bottom:4px'>
                {seg_icon} {seg}
            </div>
            <div style='font-size:0.85rem;color:#6b6b8a;margin-bottom:16px'>Customer ID: {selected_cust}</div>
            <div style='display:grid;grid-template-columns:repeat(3,1fr);gap:12px'>
                <div style='background:#1a1a26;border-radius:8px;padding:12px;text-align:center'>
                    <div style='font-size:0.65rem;color:#6b6b8a;margin-bottom:4px'>RECENCY</div>
                    <div style='font-size:1.2rem;font-weight:700'>{int(r['Recency'])} days</div>
                </div>
                <div style='background:#1a1a26;border-radius:8px;padding:12px;text-align:center'>
                    <div style='font-size:0.65rem;color:#6b6b8a;margin-bottom:4px'>FREQUENCY</div>
                    <div style='font-size:1.2rem;font-weight:700'>{int(r['Frequency'])} orders</div>
                </div>
                <div style='background:#1a1a26;border-radius:8px;padding:12px;text-align:center'>
                    <div style='font-size:0.65rem;color:#6b6b8a;margin-bottom:4px'>MONETARY</div>
                    <div style='font-size:1.2rem;font-weight:700'>₹{r['Monetary']:,.0f}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Strategy for this customer
        strategies_text = {
            'Champion': '🏆 This is your best customer! Give VIP loyalty coupons, cashback and early access to new products.',
            'Loyal':    '💜 Loyal customer — send exclusive combo deals and upsell to premium products. Ask for referrals!',
            'At Risk':  '⚠️ This customer is drifting away! Send a 15-20% win-back discount immediately.',
            'Lost':     '🔴 Lost customer. Send a strong 25% re-engagement offer. If no response in 30 days, pause marketing.'
        }
        st.info(strategies_text.get(seg, ''))

# ── Manual Entry to Predict Segment ───────────────────────
st.markdown("---")
st.markdown("### ✏️ Predict Segment for New Customer")
st.markdown("Enter customer details to predict which segment they would fall into:")

mc1, mc2, mc3 = st.columns(3)
with mc1:
    m_recency   = st.number_input("Days since last purchase", 0, 365, 30)
with mc2:
    m_frequency = st.number_input("Number of orders", 1, 50, 3)
with mc3:
    m_monetary  = st.number_input("Total amount spent (₹)", 0, 100000, 5000)

if st.button("🔮 Predict Segment", type="primary"):
    score = 0
    # Recency score
    if m_recency <= 30:   score += 4
    elif m_recency <= 90: score += 3
    elif m_recency <= 180: score += 2
    else:                  score += 1
    # Frequency score
    if m_frequency >= 8:   score += 4
    elif m_frequency >= 5: score += 3
    elif m_frequency >= 3: score += 2
    else:                   score += 1
    # Monetary score
    if m_monetary >= 10000:  score += 4
    elif m_monetary >= 5000: score += 3
    elif m_monetary >= 2000: score += 2
    else:                     score += 1

    if score >= 10:   pred_seg = 'Champion'
    elif score >= 7:  pred_seg = 'Loyal'
    elif score >= 5:  pred_seg = 'At Risk'
    else:             pred_seg = 'Lost'

    seg_color = seg_colors.get(pred_seg, '#6b6b8a')
    seg_icon  = seg_icons.get(pred_seg, '👤')

    st.markdown(f"""
    <div style='background:#12121a;border:2px solid {seg_color};border-radius:14px;padding:20px;margin-top:12px;text-align:center'>
        <div style='font-size:0.7rem;color:{seg_color};text-transform:uppercase;letter-spacing:2px;margin-bottom:8px'>Predicted Segment</div>
        <div style='font-size:2.5rem;font-weight:800;color:{seg_color};font-family:Syne,sans-serif'>{seg_icon} {pred_seg}</div>
        <div style='font-size:0.8rem;color:#6b6b8a;margin-top:8px'>RFM Score: {score}/12</div>
    </div>
    """, unsafe_allow_html=True)
    st.info(strategies_text.get(pred_seg, ''))
