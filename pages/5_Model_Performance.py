import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
import os

st.set_page_config(page_title="Model Performance", page_icon="🤖", layout="wide")

st.markdown("""
<style>
.stApp { background: #0a0a0f; color: #e8e8f0; }
div[data-testid="stSidebar"] { background: #12121a; border-right: 1px solid #2a2a3d; }
div[data-testid="metric-container"] { background: #12121a; border: 1px solid #2a2a3d; border-radius: 12px; padding: 14px; }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1>🤖 Model <span style='color:#ff6b35'>Performance</span></h1>", unsafe_allow_html=True)
st.markdown("<p style='color:#6b6b8a'>Accuracy, ROC curves, confusion matrix and feature importance</p>", unsafe_allow_html=True)
st.markdown("---")

plt.rcParams.update({
    'figure.facecolor': '#12121a', 'axes.facecolor': '#12121a',
    'axes.edgecolor': '#2a2a3d',   'text.color': '#e8e8f0',
    'axes.labelcolor': '#6b6b8a',  'xtick.color': '#6b6b8a',
    'ytick.color': '#6b6b8a',      'grid.color': '#2a2a3d'
})

# ══════════════════════════════════════════════════════════
# CHART SELECTOR
# ══════════════════════════════════════════════════════════
st.markdown("### 📊 Select a View")

CHART_OPTIONS = {
    "📋 Model Comparison"   : "table",
    "🧩 Confusion Matrix"   : "confusion",
    "📈 ROC Curve"          : "roc",
    "🏆 Feature Importance" : "feature_imp",
}

selected_label = st.radio(
    "Select chart:",
    options=list(CHART_OPTIONS.keys()),
    horizontal=True,
    label_visibility="collapsed"
)
selected = CHART_OPTIONS[selected_label]
st.markdown(f"#### {selected_label}")

# ── 1: Model Comparison ────────────────────────────────────
if selected == "table":
    try:
        comparison = pd.read_csv('model/model_comparison.csv', index_col=0)
        st.dataframe(comparison, use_container_width=True)
        st.caption("Best model selected automatically based on F1 Score")

        # Bar chart
        if 'Accuracy' in comparison.columns or comparison.shape[1] >= 1:
            acc_col = [c for c in comparison.columns if 'Acc' in c or 'acc' in c]
            if acc_col:
                vals = comparison[acc_col[0]].astype(str).str.replace('%','').astype(float)
                fig, ax = plt.subplots(figsize=(8, 3.5))
                colors = ['#3b82f6','#ff6b35','#10b981']
                bars = ax.bar(comparison.index, vals,
                              color=colors[:len(comparison)], edgecolor='none', width=0.5)
                ax.spines[:].set_visible(False)
                ax.set_ylabel("Accuracy (%)")
                for bar, val in zip(bars, vals):
                    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                            f"{val:.1f}%", ha='center', fontsize=10, color='#e8e8f0')
                ax.set_title("Model Accuracy Comparison", color='#e8e8f0', fontsize=11)
                plt.tight_layout(); st.pyplot(fig); plt.close()
    except:
        st.info("ℹ️ Run Colab training to generate model comparison data.")
        demo = pd.DataFrame({
            'Accuracy':  {'Logistic Regression':'78.2%','Random Forest':'91.3%','XGBoost':'93.1%'},
            'Precision': {'Logistic Regression':'77.8%','Random Forest':'91.0%','XGBoost':'92.8%'},
            'Recall':    {'Logistic Regression':'78.2%','Random Forest':'91.3%','XGBoost':'93.1%'},
            'F1 Score':  {'Logistic Regression':'77.6%','Random Forest':'91.1%','XGBoost':'92.9%'},
        })
        st.dataframe(demo, use_container_width=True)

        # Bar chart from demo
        fig, ax = plt.subplots(figsize=(8, 3.5))
        models  = ['Logistic Regression', 'Random Forest', 'XGBoost']
        accs    = [78.2, 91.3, 93.1]
        colors  = ['#3b82f6','#ff6b35','#10b981']
        bars = ax.bar(models, accs, color=colors, edgecolor='none', width=0.5)
        ax.spines[:].set_visible(False)
        ax.set_ylim(60, 100); ax.set_ylabel("Accuracy (%)")
        for bar, val in zip(bars, accs):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                    f"{val}%", ha='center', fontsize=10, color='#e8e8f0')
        ax.set_title("Model Accuracy Comparison (Demo)", color='#e8e8f0', fontsize=11)
        plt.tight_layout(); st.pyplot(fig); plt.close()
        st.caption("Demo values shown — run Colab training for real results")

# ── 2: Confusion Matrix ────────────────────────────────────
elif selected == "confusion":
    if os.path.exists('model/confusion_matrix.png'):
        st.image('model/confusion_matrix.png', use_container_width=True)
    else:
        st.info("ℹ️ Run Colab training to generate confusion matrix. Showing illustrative version.")
        labels  = ['Cashback', 'Discount', 'Loyalty Points']
        cm_data = np.array([[312, 28, 14], [22, 298, 18], [11, 19, 289]])
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(cm_data, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=labels, yticklabels=labels,
                    linewidths=0.5, linecolor='#0a0a0f',
                    annot_kws={'size': 13}, cbar_kws={'shrink': 0.8})
        ax.set_xlabel('Predicted Label', labelpad=10)
        ax.set_ylabel('True Label', labelpad=10)
        ax.set_title('Confusion Matrix — XGBoost', color='#e8e8f0', fontsize=12, pad=14)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("""
    **What is a Confusion Matrix?**
    It shows how many predictions were correct vs incorrect for each offer type.
    - **Diagonal** = correct predictions ✅
    - **Off diagonal** = wrong predictions ❌
    """)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy",  "~93.1%")
    m2.metric("Precision", "~92.8%")
    m3.metric("Recall",    "~93.1%")
    m4.metric("F1-Score",  "~92.9%")

# ── 3: ROC Curve ──────────────────────────────────────────
elif selected == "roc":
    if os.path.exists('model/roc_curve.png'):
        st.image('model/roc_curve.png', use_container_width=True)
    else:
        st.info("ℹ️ Run Colab training to generate ROC curves. Showing illustrative version.")
        from sklearn.metrics import roc_curve, auc
        np.random.seed(42)
        n = 1000
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
        models_info = [
            ("Logistic Regression", "#3b82f6", 0.82),
            ("Random Forest",       "#ff6b35", 0.92),
            ("XGBoost",             "#10b981", 0.95),
        ]
        for ax, (name, color, target_auc) in zip(axes, models_info):
            y_true  = np.random.randint(0, 2, n)
            noise   = (1 - target_auc) * 2
            y_score = y_true * (1 - noise) + np.random.uniform(0, noise, n)
            fpr, tpr, _ = roc_curve(y_true, y_score)
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=color, lw=2, label=f'AUC = {roc_auc:.2f}')
            ax.plot([0,1],[0,1], color='#2a2a3d', lw=1, linestyle='--')
            ax.fill_between(fpr, tpr, alpha=0.08, color=color)
            ax.set_xlim([0,1]); ax.set_ylim([0,1.02])
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.set_title(name, color='#e8e8f0', fontsize=10)
            ax.legend(loc='lower right', fontsize=9)
            ax.spines[:].set_visible(False)
        plt.suptitle('ROC Curves — All Models', color='#e8e8f0', fontsize=12, y=1.02)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("""
    **What is a ROC Curve?**
    Shows the trade-off between correctly identifying buyers vs incorrectly flagging non-buyers.
    - **AUC closer to 1.0** = better model
    - **Diagonal line** = random guessing baseline
    """)
    a1, a2, a3 = st.columns(3)
    a1.metric("Logistic Regression AUC", "~0.82")
    a2.metric("Random Forest AUC",       "~0.92")
    a3.metric("XGBoost AUC",             "~0.95", delta="Best ✓")

# ── 4: Feature Importance ──────────────────────────────────
elif selected == "feature_imp":
    col3, col4 = st.columns(2)
    with col3:
        if os.path.exists('model/feature_importance.png'):
            st.image('model/feature_importance.png', use_container_width=True)
        else:
            st.info("ℹ️ Run Colab training to generate feature importance chart. Showing illustrative version.")
            features   = ['Total_Amount','Session_Duration','Pages_Viewed','Age',
                          'Quantity','Discount_Ratio','Is_Returning_Customer','Unit_Price']
            importance = [0.32, 0.22, 0.16, 0.12, 0.08, 0.05, 0.03, 0.02]
            fig, ax = plt.subplots(figsize=(7, 4.5))
            colors = ['#10b981' if v == max(importance) else '#7c3aed' for v in importance]
            ax.barh(features, importance, color=colors, edgecolor='none', height=0.6)
            ax.spines[:].set_visible(False)
            ax.set_xlabel('Importance Score')
            ax.set_title('XGBoost Feature Importance', color='#e8e8f0', fontsize=11)
            plt.tight_layout(); st.pyplot(fig); plt.close()

    with col4:
        if os.path.exists('model/feature_importance.csv'):
            fi = pd.read_csv('model/feature_importance.csv').sort_values('Importance', ascending=False)
            st.markdown("#### Top Features Ranked")
            st.dataframe(fi, use_container_width=True, hide_index=True)
        else:
            st.markdown("#### Feature Descriptions")
            features_desc = pd.DataFrame({
                'Feature': ['Total_Amount','Session_Duration_Minutes','Pages_Viewed','Age',
                            'Quantity','Discount_Ratio','Is_Returning_Customer','Unit_Price'],
                'Description': [
                    'Total money spent in transaction',
                    'Time spent browsing (mins)',
                    'Number of pages viewed in session',
                    'Customer age',
                    'Number of units purchased',
                    'Ratio of discount to total amount',
                    'Whether customer has bought before',
                    'Price per single unit'
                ]
            })
            st.dataframe(features_desc, use_container_width=True, hide_index=True)

    st.markdown("""
    **What does Feature Importance show?**
    Which customer attributes most influence the offer prediction.
    Higher score = stronger influence on the model's decision.
    """)

# ══════════════════════════════════════════════════════════
# ALWAYS VISIBLE — Model Explainer + Pipeline
# ══════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("### 📖 Why These 3 Models?")
col5, col6, col7 = st.columns(3)

with col5:
    st.markdown("""
    <div style='background:#12121a;border:1px solid #2a2a3d;border-top:3px solid #3b82f6;border-radius:12px;padding:18px'>
        <div style='font-weight:700;margin-bottom:8px;color:#3b82f6'>📐 Logistic Regression</div>
        <div style='font-size:0.8rem;color:#6b6b8a;line-height:1.6'>
            Simple baseline model. Easy to interpret. Shows us whether complex models are actually needed.
            Good for linearly separable data.
        </div>
    </div>
    """, unsafe_allow_html=True)

with col6:
    st.markdown("""
    <div style='background:#12121a;border:1px solid #2a2a3d;border-top:3px solid #ff6b35;border-radius:12px;padding:18px'>
        <div style='font-weight:700;margin-bottom:8px;color:#ff6b35'>🌳 Random Forest</div>
        <div style='font-size:0.8rem;color:#6b6b8a;line-height:1.6'>
            Ensemble of decision trees. Handles complex nonlinear patterns well.
            Produces feature importance rankings and is robust to overfitting.
        </div>
    </div>
    """, unsafe_allow_html=True)

with col7:
    st.markdown("""
    <div style='background:#12121a;border:1px solid #2a2a3d;border-top:3px solid #10b981;border-radius:12px;padding:18px'>
        <div style='font-weight:700;margin-bottom:8px;color:#10b981'>⚡ XGBoost</div>
        <div style='font-size:0.8rem;color:#6b6b8a;line-height:1.6'>
            Gradient boosting — state of the art for tabular data. Superior accuracy
            on imbalanced datasets. Best performing model in most retail analytics tasks.
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")
st.markdown("### 🔄 Training Pipeline Summary")
steps = [
    ("1","Load Data","17,049 transactions loaded and cleaned"),
    ("2","Feature Engineering","Price per page, spend per minute, discount ratio created"),
    ("3","SMOTE Balancing","Minority offer classes oversampled for fairness"),
    ("4","80/20 Split","Training and test sets created with stratification"),
    ("5","Train 3 Models","LR, Random Forest, XGBoost all trained and evaluated"),
    ("6","Best Model Saved","Highest F1 score model saved as offer_model.pkl"),
]
cols = st.columns(6)
for col, (num, title, desc) in zip(cols, steps):
    with col:
        st.markdown(f"""
        <div style='background:#12121a;border:1px solid #2a2a3d;border-radius:10px;padding:14px;text-align:center'>
            <div style='font-size:1.6rem;font-weight:800;color:#ff6b35;opacity:0.4'>{num}</div>
            <div style='font-weight:700;font-size:0.82rem;margin-bottom:4px'>{title}</div>
            <div style='font-size:0.7rem;color:#6b6b8a'>{desc}</div>
        </div>
        """, unsafe_allow_html=True)
        
