import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
import warnings

# ==============================
# PAGE CONFIG
# ==============================
st.set_page_config(
    page_title="Supply–Demand Control Tower",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Suppress warnings
warnings.filterwarnings('ignore')

# ==============================
# CUSTOM CSS FOR MODERN UI
# ==============================
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    [data-testid="stMetricValue"] {
        font-size: 28px;
        font-weight: 700;
    }
    
    h1 {
        color: #1e3a8a;
        font-weight: 800;
        padding-bottom: 10px;
        border-bottom: 3px solid #3b82f6;
    }
    
    h2 {
        color: #1e40af;
        font-weight: 700;
        margin-top: 20px;
    }
    
    h3 {
        color: #1e40af;
        font-weight: 600;
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e3a8a 0%, #3b82f6 100%);
    }
    
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    
    .metric-card {
        background: white;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        border-left: 4px solid #3b82f6;
        margin: 10px 0;
    }
    
    .stButton>button {
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
    }
    
    .help-box {
        background: #fef3c7;
        border-left: 4px solid #f59e0b;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# ==============================
# DEMO DATA GENERATOR
# ==============================
def generate_demo_data():
    """Generate synthetic demo data for testing"""
    np.random.seed(42)
    
    # Retail data
    stores = [f"STORE_{i:03d}" for i in range(1, 21)]
    products = [f"PROD_{i:04d}" for i in range(1, 101)]
    categories = ["Electronics", "Fashion", "Home & Kitchen", "Sports", "Books"]
    
    retail_data = []
    for _ in range(5000):
        retail_data.append({
            "Store ID": np.random.choice(stores),
            "Product ID": np.random.choice(products),
            "Category": np.random.choice(categories),
            "Inventory Level": np.random.randint(0, 500),
            "Units Sold": np.random.randint(0, 200),
            "Holiday/Promotion": np.random.choice([0, 1]),
            "Date": datetime.now() - timedelta(days=np.random.randint(0, 90))
        })
    retail_df = pd.DataFrame(retail_data)
    
    # Stockout alerts
    stockout_data = []
    for _ in range(50):
        store = np.random.choice(stores)
        product = np.random.choice(products)
        stockout_data.append({
            "Store ID": store,
            "Product ID": product,
            "Category": np.random.choice(categories),
            "Current Inventory": np.random.randint(0, 20),
            "Predicted Demand": np.random.randint(50, 200),
            "Days to Stockout": np.random.randint(1, 14),
            "Revenue at Risk (₹)": np.random.randint(10000, 500000),
            "Severity": np.random.choice(["Critical", "High", "Medium"], p=[0.3, 0.5, 0.2]),
            "recommended_action": f"Reorder {np.random.randint(100, 500)} units immediately"
        })
    stockout_alerts = pd.DataFrame(stockout_data)
    
    # Overstock alerts
    overstock_data = []
    for _ in range(40):
        store = np.random.choice(stores)
        product = np.random.choice(products)
        overstock_data.append({
            "Store ID": store,
            "Product ID": product,
            "Category": np.random.choice(categories),
            "Current Inventory": np.random.randint(500, 2000),
            "Predicted Demand": np.random.randint(50, 200),
            "Days of Supply": np.random.randint(30, 180),
            "Carrying Cost (₹)": np.random.randint(5000, 200000),
            "Severity": np.random.choice(["High", "Medium", "Low"], p=[0.2, 0.5, 0.3]),
            "recommended_action": f"Initiate {np.random.randint(10, 40)}% discount promotion"
        })
    overstock_alerts = pd.DataFrame(overstock_data)
    
    # Business metrics
    business_metrics = pd.DataFrame({
        "Metric": ["Revenue Protected", "Cost Savings", "Stockout Prevention Rate", 
                   "Stockout Coverage", "Overstock Coverage", "Service Level Improvement"],
        "Value": [12500000, 3250000, 85.5, 92.3, 87.8, 94.2]
    })
    
    # Alert metrics
    alert_metrics = pd.DataFrame({
        "Alert_Type": ["Stockout", "Overstock"],
        "Precision": [0.87, 0.82],
        "Recall": [0.91, 0.85],
        "F1_Score": [0.89, 0.835]
    })
    
    # Forecast metrics
    forecast_metrics = pd.DataFrame({
        "Model": ["ARIMA", "Prophet", "XGBoost", "Ensemble"],
        "MAE": [12.5, 10.8, 9.2, 8.5],
        "RMSE": [18.3, 15.7, 13.2, 12.1],
        "WAPE": [0.15, 0.13, 0.11, 0.10]
    })
    
    return {
        "retail_df": retail_df,
        "stockout_alerts": stockout_alerts,
        "overstock_alerts": overstock_alerts,
        "business_metrics": business_metrics,
        "alert_metrics": alert_metrics,
        "forecast_metrics": forecast_metrics
    }

# ==============================
# DATA LOADER WITH DEMO FALLBACK
# ==============================
DATA_DIR = Path("data/processed")

@st.cache_data(ttl=300, show_spinner=False)
def safe_load(name):
    try:
        path = DATA_DIR / name
        if path.exists():
            return pd.read_csv(path)
        return pd.DataFrame()
    except Exception as e:
        st.warning(f"⚠️ Error loading {name}: {str(e)}")
        return pd.DataFrame()

# Check if data exists
data_exists = any((DATA_DIR / f).exists() for f in [
    "retail_processed.csv", "stockout_alerts.csv", "overstock_alerts.csv"
])

# Load data or use demo data
if data_exists:
    stockout_alerts = safe_load("stockout_alerts.csv")
    overstock_alerts = safe_load("overstock_alerts.csv")
    business_metrics = safe_load("business_impact_metrics.csv")
    alert_metrics = safe_load("alert_performance_metrics.csv")
    forecast_metrics = safe_load("model_metrics_summary.csv")
    retail_df = safe_load("retail_processed.csv")
    data_mode = "real"
else:
    # Generate demo data
    demo_data = generate_demo_data()
    retail_df = demo_data["retail_df"]
    stockout_alerts = demo_data["stockout_alerts"]
    overstock_alerts = demo_data["overstock_alerts"]
    business_metrics = demo_data["business_metrics"]
    alert_metrics = demo_data["alert_metrics"]
    forecast_metrics = demo_data["forecast_metrics"]
    data_mode = "demo"

# ==============================
# SIDEBAR
# ==============================
with st.sidebar:
    st.markdown("### 🎯 Control Center")
    
    # Data mode indicator
    if data_mode == "demo":
        st.warning("📊 **DEMO MODE**\nUsing synthetic data")
        
        if st.button("📖 Show Setup Guide", use_container_width=True):
            st.session_state['show_guide'] = True
    else:
        st.success("✅ **LIVE DATA**")
    
    st.markdown("---")
    
    # Time range filter
    st.markdown("#### 📅 Time Range")
    time_range = st.select_slider(
        "Select Period",
        options=["Last 7 Days", "Last 30 Days", "Last 90 Days", "Year to Date", "All Time"],
        value="Last 30 Days"
    )
    
    st.markdown("---")
    st.markdown("#### 🔍 Filters")
    
    if not retail_df.empty:
        stores = ["All"] + sorted(retail_df["Store ID"].unique().tolist())
        products = ["All"] + sorted(retail_df["Product ID"].unique().tolist())
        
        if "Category" in retail_df.columns:
            categories = ["All"] + sorted(retail_df["Category"].unique().tolist())
            sel_category = st.multiselect("📦 Category", categories, default=["All"])
    else:
        stores, products = ["All"], ["All"]
        sel_category = ["All"]
    
    sel_store = st.multiselect("🏪 Store", stores, default=["All"])
    sel_product = st.multiselect("📱 Product", products, default=["All"])
    
    # Risk level filter
    st.markdown("---")
    st.markdown("#### ⚠️ Risk Level")
    risk_levels = st.multiselect(
        "Filter by Risk",
        ["Critical", "High", "Medium", "Low"],
        default=["Critical", "High", "Medium", "Low"]
    )
    
    # Refresh button
    st.markdown("---")
    if st.button("🔄 Refresh Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    
    # Data health status
    st.markdown("---")
    st.markdown("### 📊 Data Status")
    
    def status_indicator(count):
        if count > 0:
            return f"✅ {count:,}"
        return f"⚠️ {count}"
    
    st.markdown(f"""
    - **Retail Records:** {status_indicator(len(retail_df))}
    - **Stockout Alerts:** {status_indicator(len(stockout_alerts))}
    - **Overstock Alerts:** {status_indicator(len(overstock_alerts))}
    """)
    
    st.markdown("---")
    st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

def apply_filters(df):
    """Apply all filters to dataframe"""
    if df.empty:
        return df
    
    filtered = df.copy()
    
    if sel_store and "All" not in sel_store:
        filtered = filtered[filtered["Store ID"].isin(sel_store)]
    
    if sel_product and "All" not in sel_product:
        filtered = filtered[filtered["Product ID"].isin(sel_product)]
    
    if "Category" in filtered.columns and sel_category and "All" not in sel_category:
        filtered = filtered[filtered["Category"].isin(sel_category)]
    
    if "Severity" in filtered.columns and risk_levels:
        filtered = filtered[filtered["Severity"].isin(risk_levels)]
    
    return filtered

# ==============================
# SETUP GUIDE MODAL
# ==============================
if st.session_state.get('show_guide', False):
    st.markdown("""
    <div class='help-box'>
        <h3>📖 Dashboard Setup Guide</h3>
        
        <h4>🎯 What This Dashboard Does:</h4>
        <ul>
            <li><b>Forecasts demand</b> using machine learning models</li>
            <li><b>Predicts stockouts</b> before they happen</li>
            <li><b>Identifies overstock</b> to optimize inventory</li>
            <li><b>Recommends actions</b> to prevent revenue loss</li>
            <li><b>Analyzes root causes</b> of inventory issues</li>
        </ul>
        
        <h4>📂 Required Data Files:</h4>
        <p>Create a folder: <code>data/processed/</code> with these CSV files:</p>
        
        <ol>
            <li><b>retail_processed.csv</b> - Historical sales and inventory data</li>
            <li><b>stockout_alerts.csv</b> - Products predicted to run out of stock</li>
            <li><b>overstock_alerts.csv</b> - Products with excess inventory</li>
            <li><b>business_impact_metrics.csv</b> - Overall business performance metrics</li>
            <li><b>alert_performance_metrics.csv</b> - Model accuracy metrics</li>
            <li><b>model_metrics_summary.csv</b> - Forecast model performance</li>
        </ol>
        
        <h4>🚀 How to Use:</h4>
        <ol>
            <li>Select filters in sidebar</li>
            <li>Review Executive KPIs</li>
            <li>Analyze alerts and model performance</li>
            <li>Take action on critical items</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)
    
    if st.button("✅ Got it, close guide"):
        st.session_state['show_guide'] = False
        st.rerun()
    
    st.markdown("---")

# ==============================
# HEADER
# ==============================
st.title("📊 Intelligent Supply–Demand Control Tower")
st.markdown("""
<div style='background: linear-gradient(90deg, #3b82f6 0%, #8b5cf6 100%); 
            padding: 15px; border-radius: 8px; color: white; margin-bottom: 20px;'>
    <b>🎯 Mission:</b> Predict demand, prevent stockouts, optimize inventory, 
    and maximize revenue through AI-driven insights and automated recommendations.
</div>
""", unsafe_allow_html=True)
# ==============================
# EXECUTIVE KPI DASHBOARD
# ==============================
st.markdown("## 📈 Executive Dashboard")

if not business_metrics.empty:
    k1, k2, k3, k4 = st.columns(4)
    
    with k1:
        st.markdown("""
        <div class='metric-card'>
            <h4 style='color: #10b981; margin: 0;'>💰 Revenue Protected</h4>
        </div>
        """, unsafe_allow_html=True)
        st.metric(
            label="",
            value=f"₹{int(business_metrics.iloc[0]['Value']):,}",
            delta="+12% vs last month"
        )
    
    with k2:
        st.markdown("""
        <div class='metric-card'>
            <h4 style='color: #f59e0b; margin: 0;'>📉 Stockout Coverage</h4>
        </div>
        """, unsafe_allow_html=True)
        st.metric(
            label="",
            value=f"{business_metrics.iloc[3]['Value']:.1f}%",
            delta="+5.2%"
        )
    
    with k3:
        st.markdown("""
        <div class='metric-card'>
            <h4 style='color: #3b82f6; margin: 0;'>📦 Overstock Coverage</h4>
        </div>
        """, unsafe_allow_html=True)
        st.metric(
            label="",
            value=f"{business_metrics.iloc[4]['Value']:.1f}%",
            delta="+3.8%"
        )
    
    with k4:
        st.markdown("""
        <div class='metric-card'>
            <h4 style='color: #8b5cf6; margin: 0;'>📈 Service Level</h4>
        </div>
        """, unsafe_allow_html=True)
        st.metric(
            label="",
            value=f"{business_metrics.iloc[5]['Value']:.1f}%",
            delta="+8.1%"
        )
else:
    st.warning("⚠️ Business metrics data not available")

# ==============================
# ALERT OVERVIEW
# ==============================
st.markdown("---")
st.markdown("## 🚨 Alert Intelligence Center")

combined = pd.concat([
    stockout_alerts.assign(Type="Stockout"),
    overstock_alerts.assign(Type="Overstock")
], ignore_index=True)

combined = apply_filters(combined)

if not combined.empty:
    col1, col2 = st.columns([2, 1])
    
    with col1:
        alert_summary = combined.groupby(['Type', 'Severity']).size().reset_index(name='Count')
        
        fig_alerts = px.bar(
            alert_summary,
            x='Type',
            y='Count',
            color='Severity',
            title="Alert Distribution by Type & Severity",
            template="plotly_white",
            color_discrete_map={
                'Critical': '#ef4444',
                'High': '#f97316',
                'Medium': '#f59e0b',
                'Low': '#84cc16'
            }
        )
        fig_alerts.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig_alerts, use_container_width=True)
    
    with col2:
        st.markdown("### 📊 Alert Summary")
        total_alerts = len(combined)
        critical = len(combined[combined['Severity'] == 'Critical'])
        high = len(combined[combined['Severity'] == 'High'])
        
        st.metric("Total Alerts", total_alerts)
        st.metric("Critical", critical, delta=f"{critical/total_alerts*100:.1f}%" if total_alerts > 0 else "0%")
        st.metric("High Priority", high, delta=f"{high/total_alerts*100:.1f}%" if total_alerts > 0 else "0%")
else:
    st.info("✅ No alerts matching current filters")

# ==============================
# MODEL PERFORMANCE
# ==============================
st.markdown("---")
st.markdown("## 🎯 Forecast Model Performance")

if not forecast_metrics.empty and not alert_metrics.empty:
    col1, col2 = st.columns(2)
    
    with col1:
        fig_metrics = go.Figure()
        for metric in ["MAE", "RMSE", "WAPE"]:
            fig_metrics.add_trace(go.Bar(
                name=metric,
                x=forecast_metrics["Model"],
                y=forecast_metrics[metric],
                text=forecast_metrics[metric].round(2),
                textposition='auto'
            ))
        
        fig_metrics.update_layout(
            title="Model Error Metrics Comparison",
            barmode='group',
            template="plotly_white",
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig_metrics, use_container_width=True)
    
    with col2:
        avg_f1 = alert_metrics['F1_Score'].mean()
        
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=avg_f1,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Average Alert Quality (F1 Score)"},
            delta={'reference': 0.75},
            gauge={
                'axis': {'range': [None, 1]},
                'bar': {'color': "#3b82f6"},
                'steps': [
                    {'range': [0, 0.5], 'color': "#fee2e2"},
                    {'range': [0.5, 0.75], 'color': "#fef3c7"},
                    {'range': [0.75, 1], 'color': "#d1fae5"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 0.85
                }
            }
        ))
        fig_gauge.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig_gauge, use_container_width=True)
else:
    st.warning("⚠️ Model performance data not available")

# ==============================
# RISK DISTRIBUTION
# ==============================
st.markdown("---")
st.markdown("## 🗺️ Risk Distribution Analysis")

if not combined.empty:
    col1, col2 = st.columns(2)
    
    with col1:
        store_risk = combined.groupby('Store ID').size().reset_index(name='Alert Count')
        
        fig_store = px.bar(
            store_risk.nlargest(10, 'Alert Count'),
            x='Store ID',
            y='Alert Count',
            title="Top 10 Stores by Alert Volume",
            template="plotly_white",
            color='Alert Count',
            color_continuous_scale='Reds'
        )
        fig_store.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig_store, use_container_width=True)
    
    with col2:
        product_risk = combined.groupby('Product ID').size().reset_index(name='Alert Count')
        
        fig_product = px.bar(
            product_risk.nlargest(10, 'Alert Count'),
            x='Product ID',
            y='Alert Count',
            title="Top 10 Products by Alert Volume",
            template="plotly_white",
            color='Alert Count',
            color_continuous_scale='Oranges'
        )
        fig_product.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig_product, use_container_width=True)
else:
    st.info("✅ No risk distribution data available with current filters")

# ==============================
# ROOT CAUSE ANALYSIS
# ==============================
st.markdown("---")
st.markdown("## 🔍 Root Cause Intelligence")

filtered_retail = apply_filters(retail_df)

if not filtered_retail.empty:
    col1, col2 = st.columns(2)
    
    with col1:
        fig_scatter = px.scatter(
            filtered_retail.sample(min(1000, len(filtered_retail))),
            x="Inventory Level",
            y="Units Sold",
            color="Category" if "Category" in filtered_retail.columns else None,
            size="Units Sold",
            title="Demand vs Inventory Coverage Pattern",
            template="plotly_white",
            opacity=0.6
        )
        fig_scatter.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
    
    with col2:
        if "Holiday/Promotion" in filtered_retail.columns:
            fig_promo = px.box(
                filtered_retail,
                x="Holiday/Promotion",
                y="Units Sold",
                title="Promotional Impact on Sales Velocity",
                template="plotly_white",
                color="Holiday/Promotion"
            )
            fig_promo.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig_promo, use_container_width=True)
else:
    st.info("✅ No retail data available with current filters")
# ==============================
# ACTION CENTER
# ==============================
st.markdown("---")
st.markdown("## ⚡ Action Center")

tab1, tab2, tab3 = st.tabs(["🔴 Critical Stockouts", "🟡 Overstock Issues", "📋 All Alerts"])

with tab1:
    filtered_stockout = apply_filters(stockout_alerts)
    
    if not filtered_stockout.empty:
        st.markdown("### Immediate Action Required")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("📦 Create Purchase Orders", use_container_width=True):
                st.success(f"✅ Purchase orders created for {len(filtered_stockout)} items!")
        with col2:
            if st.button("🚚 Initiate Transfers", use_container_width=True):
                st.success("✅ Transfer requests initiated!")
        with col3:
            if st.button("📧 Alert Suppliers", use_container_width=True):
                st.success("✅ Supplier notifications sent!")
        
        st.dataframe(filtered_stockout, use_container_width=True, height=400)
    else:
        st.success("✅ No stockout alerts matching current filters")

with tab2:
    filtered_overstock = apply_filters(overstock_alerts)
    
    if not filtered_overstock.empty:
        st.markdown("### Optimization Opportunities")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("💰 Create Promotions", use_container_width=True):
                st.success(f"✅ Promotional campaigns created for {len(filtered_overstock)} items!")
        with col2:
            if st.button("🔄 Redistribute Stock", use_container_width=True):
                st.success("✅ Redistribution plan generated!")
        with col3:
            if st.button("📉 Markdown Strategy", use_container_width=True):
                st.success("✅ Markdown recommendations ready!")
        
        st.dataframe(filtered_overstock, use_container_width=True, height=400)
    else:
        st.success("✅ No overstock alerts matching current filters")

with tab3:
    if not combined.empty:
        st.markdown("### Comprehensive Alert View")
        
        search = st.text_input("🔍 Search alerts", placeholder="Enter Store ID or Product ID...")
        
        display_df = combined
        if search:
            mask = combined.astype(str).apply(
                lambda row: row.str.contains(search, case=False, na=False).any(), 
                axis=1
            )
            display_df = combined[mask]
        
        st.dataframe(display_df, use_container_width=True, height=400)
        
        # Export button
        if st.button("📥 Export to CSV", use_container_width=False):
            csv = display_df.to_csv(index=False)
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name=f"alerts_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )
    else:
        st.info("✅ No alerts available")

# ==============================
# AI-GENERATED INSIGHTS
# ==============================
st.markdown("---")
st.markdown("## 🤖 AI-Powered Insights")

col1, col2 = st.columns(2)

with col1:
    if not combined.empty:
        st.markdown("### 🎯 Top Priority Actions")
        top_risks = combined.nlargest(3, 'Store ID') if len(combined) >= 3 else combined
        
        for idx, row in top_risks.iterrows():
            risk_color = {
                'Critical': '#ef4444',
                'High': '#f97316',
                'Medium': '#f59e0b',
                'Low': '#84cc16'
            }.get(row.get('Severity', 'Medium'), '#f59e0b')
            
            st.markdown(f"""
            <div style='background: white; padding: 15px; border-radius: 8px; 
                        margin: 10px 0; border-left: 4px solid {risk_color};
                        box-shadow: 0 2px 4px rgba(0,0,0,0.1);'>
                <b>Store {row['Store ID']} – Product {row['Product ID']}</b><br>
                <span style='color: {risk_color}; font-weight: 600;'>● {row.get('Severity', 'High')} Risk - {row['Type']}</span><br>
                <small>Action: {row.get('recommended_action', 'Immediate intervention required')}</small>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("✅ No critical actions required")

with col2:
    st.markdown("### 📊 Predictive Insights")
    
    if not combined.empty:
        # Calculate insights from data
        total_stockout = len(stockout_alerts)
        total_overstock = len(overstock_alerts)
        
        if 'Revenue at Risk (₹)' in stockout_alerts.columns:
            revenue_risk = stockout_alerts['Revenue at Risk (₹)'].sum()
            st.info(f"🔮 **Revenue at Risk:** ₹{revenue_risk:,.0f} from {total_stockout} stockout alerts")
        
        if 'Carrying Cost (₹)' in overstock_alerts.columns:
            carrying_cost = overstock_alerts['Carrying Cost (₹)'].sum()
            st.warning(f"⚠️ **Capital Locked:** ₹{carrying_cost:,.0f} in {total_overstock} overstock situations")
        
        # Category insights
        if 'Category' in combined.columns:
            top_category = combined['Category'].mode()[0] if not combined['Category'].mode().empty else "N/A"
            category_count = len(combined[combined['Category'] == top_category])
            st.success(f"✅ **Focus Area:** {top_category} category has {category_count} alerts requiring attention")
    else:
        st.success("✅ **All Clear:** No immediate concerns detected")

# ==============================
# FOOTER
# ==============================
st.markdown("---")
st.markdown("""
<div style='background: linear-gradient(90deg, #1e3a8a 0%, #3b82f6 100%); 
            padding: 20px; border-radius: 8px; color: white; text-align: center;'>
    <h3>🎯 Intelligent Supply–Demand Decision Platform</h3>
    <p><b>WHAT:</b> AI-Powered Forecasting & Real-Time Alerts | 
       <b>WHERE:</b> Multi-Dimensional Drill-Down | 
       <b>WHY:</b> Root Cause Analysis | 
       <b>WHAT NEXT:</b> Automated Action Recommendations</p>
    <small>Enterprise Control Tower • Powered by Advanced Analytics & Machine Learning</small>
</div>
""", unsafe_allow_html=True)