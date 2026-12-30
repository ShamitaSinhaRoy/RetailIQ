import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Sales Analysis", page_icon="📊", layout="wide")

st.markdown("""
<style>
.stApp { background: #0a0a0f; color: #e8e8f0; }
div[data-testid="stSidebar"] { background: #12121a; border-right: 1px solid #2a2a3d; }
div[data-testid="metric-container"] { background: #12121a; border: 1px solid #2a2a3d; border-radius: 12px; padding: 14px; }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1>📊 Sales <span style='color:#ff6b35'>Analysis</span></h1>", unsafe_allow_html=True)
st.markdown("<p style='color:#6b6b8a'>Real dataset insights — 17,049 transactions across 8 categories</p>", unsafe_allow_html=True)
st.markdown("---")

@st.cache_data
def load_data():
    df = pd.read_csv('data/retail_sales_dataset.csv')
    df.columns = df.columns.str.strip()
    df['Date'] = pd.to_datetime(df['Date'])
    df['Month']     = df['Date'].dt.to_period('M').astype(str)
    df['DayName']   = df['Date'].dt.day_name()
    df['MonthName'] = df['Date'].dt.strftime('%b %Y')
    df['Is_Returning_Customer'] = (
        df['Is_Returning_Customer'].astype(str).str.strip().str.lower()
        .map({'true':1,'false':0,'1':1,'0':0}).fillna(0).astype(int)
    )
    drop_cols = ['City','Payment_Method','Device_Type','Delivery_Time_Days']
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)
    df.dropna(inplace=True)
    return df

try:
    df = load_data()
except FileNotFoundError:
    st.error("❌ Dataset not found. Place `retail_sales_dataset.csv` in the `data/` folder.")
    st.stop()

# ── Filters ────────────────────────────────────────────────
with st.expander("🔍 Filters", expanded=False):
    col1, col2, col3 = st.columns(3)
    with col1:
        categories = ['All'] + sorted(df['Product_Category'].unique().tolist())
        selected_cat = st.selectbox("Product Category", categories)
    with col2:
        genders = ['All', 'Male', 'Female', 'Other']
        selected_gender = st.selectbox("Gender", genders)
    with col3:
        age_range = st.slider("Age Range", int(df['Age'].min()), int(df['Age'].max()), (18, 75))

fdf = df.copy()
if selected_cat != 'All':    fdf = fdf[fdf['Product_Category'] == selected_cat]
if selected_gender != 'All': fdf = fdf[fdf['Gender'] == selected_gender]
fdf = fdf[(fdf['Age'] >= age_range[0]) & (fdf['Age'] <= age_range[1])]

# ── KPIs ───────────────────────────────────────────────────
st.markdown("### 📈 Key Metrics")
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("💰 Total Revenue",      f"₹{fdf['Total_Amount'].sum():,.0f}")
k2.metric("🛒 Transactions",        f"{len(fdf):,}")
k3.metric("👥 Unique Customers",    f"{fdf['Customer_ID'].nunique():,}")
k4.metric("📦 Avg Order Value",     f"₹{fdf['Total_Amount'].mean():,.0f}")
k5.metric("🔄 Returning Customers", f"{fdf['Is_Returning_Customer'].sum():,}")
st.markdown("---")

plt.rcParams.update({
    'figure.facecolor': '#12121a', 'axes.facecolor': '#12121a',
    'axes.edgecolor': '#2a2a3d',   'text.color': '#e8e8f0',
    'axes.labelcolor': '#6b6b8a',  'xtick.color': '#6b6b8a',
    'ytick.color': '#6b6b8a',      'grid.color': '#2a2a3d'
})
COLORS = ['#7c3aed','#ff6b35','#10b981','#f59e0b','#ec4899','#3b82f6','#06b6d4','#84cc16']

# ══════════════════════════════════════════════════════════
# CHART SELECTOR
# ══════════════════════════════════════════════════════════
st.markdown("### 📉 Charts")

CHART_OPTIONS = {
    "🏷️ Revenue by Category"       : "revenue_category",
    "👥 Gender Split"               : "gender_split",
    "🎂 Age Distribution"           : "age_dist",
    "📅 Monthly Revenue Trend"      : "monthly_trend",
    "📆 Revenue by Day of Week"     : "day_of_week",
    "⏱️ Session Duration vs Amount" : "session_scatter",
    "🔥 Correlation Heatmap"        : "correlation",
    "📄 Pages Viewed Distribution"  : "pages_dist",
}

selected_label = st.radio(
    "Select a chart to display:",
    options=list(CHART_OPTIONS.keys()),
    horizontal=True,
    label_visibility="collapsed"
)
selected_chart = CHART_OPTIONS[selected_label]
st.markdown(f"#### {selected_label}")

# ── Chart rendering ────────────────────────────────────────
if selected_chart == "revenue_category":
    cat_rev = fdf.groupby('Product_Category')['Total_Amount'].sum().sort_values()
    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.barh(cat_rev.index, cat_rev.values,
                   color=COLORS[:len(cat_rev)], edgecolor='none', height=0.6)
    ax.spines[:].set_visible(False)
    for bar, val in zip(bars, cat_rev.values):
        ax.text(bar.get_width()+100, bar.get_y()+bar.get_height()/2,
                f'₹{val:,.0f}', va='center', fontsize=9)
    ax.set_xlabel("Total Revenue (₹)")
    plt.tight_layout(); st.pyplot(fig); plt.close()
    with st.expander("📋 Data Table"):
        st.dataframe(
            cat_rev.reset_index().rename(columns={'Product_Category':'Category','Total_Amount':'Revenue (₹)'}),
            use_container_width=True, hide_index=True)

elif selected_chart == "gender_split":
    gender_rev = fdf['Gender'].value_counts()
    fig, ax = plt.subplots(figsize=(6, 4))
    wedges, texts, autotexts = ax.pie(
        gender_rev.values, labels=gender_rev.index,
        autopct='%1.1f%%', colors=['#ec4899','#3b82f6','#10b981'],
        startangle=90, wedgeprops=dict(edgecolor='#0a0a0f', linewidth=2))
    for t in texts + autotexts: t.set_color('#e8e8f0')
    plt.tight_layout(); st.pyplot(fig); plt.close()
    with st.expander("📋 Data Table"):
        st.dataframe(
            gender_rev.reset_index().rename(columns={'index':'Gender','Gender':'Count'}),
            use_container_width=True, hide_index=True)

elif selected_chart == "age_dist":
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(fdf['Age'], bins=20, color='#ff6b35', edgecolor='#0a0a0f', alpha=0.9)
    ax.spines[:].set_visible(False)
    ax.set_xlabel('Age'); ax.set_ylabel('Count')
    ax.axvline(fdf['Age'].mean(), color='#10b981', linestyle='--', linewidth=1.5,
               label=f"Mean: {fdf['Age'].mean():.1f}")
    ax.legend()
    plt.tight_layout(); st.pyplot(fig); plt.close()
    c1, c2, c3 = st.columns(3)
    c1.metric("Mean Age", f"{fdf['Age'].mean():.1f}")
    c2.metric("Youngest", f"{fdf['Age'].min()}")
    c3.metric("Oldest",   f"{fdf['Age'].max()}")

elif selected_chart == "monthly_trend":
    monthly = fdf.groupby('Month')['Total_Amount'].sum().reset_index().sort_values('Month')
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(len(monthly)), monthly['Total_Amount'],
            color='#10b981', linewidth=2.5, marker='o', markersize=5)
    ax.fill_between(range(len(monthly)), monthly['Total_Amount'], alpha=0.15, color='#10b981')
    ax.set_xticks(range(len(monthly)))
    ax.set_xticklabels(monthly['Month'], rotation=45, ha='right', fontsize=8)
    ax.spines[:].set_visible(False); ax.set_ylabel("Revenue (₹)")
    plt.tight_layout(); st.pyplot(fig); plt.close()
    with st.expander("📋 Monthly Data Table"):
        md = monthly.copy()
        md['Total_Amount'] = md['Total_Amount'].apply(lambda x: f"₹{x:,.0f}")
        md.columns = ['Month','Revenue']
        st.dataframe(md, use_container_width=True, hide_index=True)

elif selected_chart == "day_of_week":
    day_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
    day_rev = fdf.groupby('DayName')['Total_Amount'].sum().reindex(day_order)
    fig, ax = plt.subplots(figsize=(9, 4))
    bar_colors = ['#ff6b35' if v == day_rev.max() else '#2a2a3d' for v in day_rev.values]
    ax.bar(day_rev.index, day_rev.values, color=bar_colors, edgecolor='none', width=0.6)
    ax.spines[:].set_visible(False)
    ax.set_xticklabels(day_rev.index, rotation=30, ha='right')
    ax.set_ylabel("Revenue (₹)")
    best_day = day_rev.idxmax()
    ax.set_title(f'Peak day: {best_day}', color='#ff6b35', fontsize=10)
    plt.tight_layout(); st.pyplot(fig); plt.close()
    st.info(f"📌 **{best_day}** generates the highest revenue at ₹{day_rev.max():,.0f}")

elif selected_chart == "session_scatter":
    fig, ax = plt.subplots(figsize=(9, 4))
    sample = fdf.sample(min(500, len(fdf)), random_state=42)
    scatter = ax.scatter(sample['Session_Duration_Minutes'], sample['Total_Amount'],
                         c=sample['Pages_Viewed'], cmap='plasma', alpha=0.6, s=25)
    plt.colorbar(scatter, ax=ax, label='Pages Viewed')
    ax.set_xlabel('Session Duration (mins)'); ax.set_ylabel('Total Amount (₹)')
    ax.spines[:].set_visible(False)
    plt.tight_layout(); st.pyplot(fig); plt.close()
    corr = fdf['Session_Duration_Minutes'].corr(fdf['Total_Amount'])
    st.caption(f"Pearson correlation between Session Duration and Purchase Amount: **{corr:.3f}**")

elif selected_chart == "correlation":
    corr_cols = ['Age','Quantity','Unit_Price','Total_Amount',
                 'Session_Duration_Minutes','Pages_Viewed','Discount_Amount']
    corr_cols = [c for c in corr_cols if c in fdf.columns]
    corr = fdf[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdPu', ax=ax,
                linewidths=0.5, linecolor='#0a0a0f',
                annot_kws={'size': 9}, cbar_kws={'shrink': 0.8})
    ax.set_title('Feature Correlations', color='#e8e8f0', fontsize=11)
    plt.tight_layout(); st.pyplot(fig); plt.close()

elif selected_chart == "pages_dist":
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(fdf['Pages_Viewed'], bins=18, color='#7c3aed', edgecolor='#0a0a0f', alpha=0.9)
    ax.spines[:].set_visible(False)
    ax.set_xlabel('Pages Viewed'); ax.set_ylabel('Count')
    ax.axvline(fdf['Pages_Viewed'].mean(), color='#ff6b35', linestyle='--', linewidth=1.5,
               label=f"Mean: {fdf['Pages_Viewed'].mean():.1f}")
    ax.legend()
    plt.tight_layout(); st.pyplot(fig); plt.close()
    c1, c2, c3 = st.columns(3)
    c1.metric("Mean Pages Viewed", f"{fdf['Pages_Viewed'].mean():.1f}")
    c2.metric("Min", f"{fdf['Pages_Viewed'].min()}")
    c3.metric("Max", f"{fdf['Pages_Viewed'].max()}")

# ══════════════════════════════════════════════════════════
# BOTTOM SECTIONS — always visible
# ══════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("#### 🔄 Returning vs New Customers")
rc1, rc2, rc3 = st.columns(3)
returning = fdf[fdf['Is_Returning_Customer'] == 1]
new_cust  = fdf[fdf['Is_Returning_Customer'] == 0]
rc1.metric("Returning Customers",   f"{len(returning):,}", f"{len(returning)/len(fdf)*100:.1f}%")
rc2.metric("New Customers",         f"{len(new_cust):,}",  f"{len(new_cust)/len(fdf)*100:.1f}%")
rc3.metric("Avg Spend — Returning", f"₹{returning['Total_Amount'].mean():,.0f}")

st.markdown("---")
st.markdown("#### 🏆 Top Spending Customers")
top_n = st.slider("Show top N customers", 5, 50, 10)
top_custs = fdf.groupby('Customer_ID').agg(
    Total_Spent  = ('Total_Amount', 'sum'),
    Orders       = ('Total_Amount', 'count'),
    Avg_Order    = ('Total_Amount', 'mean'),
    Fav_Category = ('Product_Category', lambda x: x.mode()[0]),
    Avg_Session  = ('Session_Duration_Minutes', 'mean'),
).sort_values('Total_Spent', ascending=False).head(top_n).reset_index()
top_custs['Total_Spent'] = top_custs['Total_Spent'].apply(lambda x: f"₹{x:,.0f}")
top_custs['Avg_Order']   = top_custs['Avg_Order'].apply(lambda x: f"₹{x:,.0f}")
top_custs['Avg_Session'] = top_custs['Avg_Session'].apply(lambda x: f"{x:.0f} mins")
top_custs.columns = ['Customer ID','Total Spent','Orders','Avg Order','Fav Category','Avg Session']
st.dataframe(top_custs, use_container_width=True, hide_index=True)

st.markdown("---")
st.markdown("#### 🛍️ Most Popular Product Categories")
pop_col1, pop_col2 = st.columns(2)
with pop_col1:
    cat_orders  = fdf['Product_Category'].value_counts().reset_index()
    cat_orders.columns = ['Category','Number of Orders']
    cat_revenue = fdf.groupby('Product_Category')['Total_Amount'].sum().reset_index()
    cat_revenue.columns = ['Category','Total Revenue']
    cat_summary = cat_orders.merge(cat_revenue, on='Category').sort_values('Number of Orders', ascending=False)
    cat_summary['Total Revenue'] = cat_summary['Total Revenue'].apply(lambda x: f"₹{x:,.0f}")
    st.dataframe(cat_summary, use_container_width=True, hide_index=True)
with pop_col2:
    fig, ax = plt.subplots(figsize=(5, 4))
    cat_count = fdf['Product_Category'].value_counts()
    ax.barh(cat_count.index, cat_count.values,
            color=COLORS[:len(cat_count)], edgecolor='none', height=0.6)
    ax.spines[:].set_visible(False)
    for i, val in enumerate(cat_count.values):
        ax.text(val+10, i, str(val), va='center', fontsize=8)
    plt.tight_layout(); st.pyplot(fig); plt.close()

st.markdown("---")
with st.expander("📄 View Raw Dataset"):
    st.dataframe(fdf.head(50), use_container_width=True)
    st.caption(f"Showing 50 of {len(fdf):,} rows")
    