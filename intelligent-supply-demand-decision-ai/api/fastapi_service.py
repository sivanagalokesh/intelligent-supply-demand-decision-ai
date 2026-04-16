from fastapi import FastAPI
import pandas as pd

app = FastAPI(
    title="Intelligent Supply–Demand Decision AI",
    description="Forecasting, Stockout & Overstock Risk API",
    version="1.0"
)

# Load processed outputs
stockout_alerts = pd.read_csv(r"C:\Users\sivan\Projects\intelligent-supply-demand-decision-ai\data\processed\stockout_alerts.csv")
overstock_alerts = pd.read_csv(r"C:\Users\sivan\Projects\intelligent-supply-demand-decision-ai\data\processed\overstock_alerts.csv")
forecast_metrics = pd.read_csv(r"C:\Users\sivan\Projects\intelligent-supply-demand-decision-ai\evaluation\data\processed\model_metrics_summary.csv")
alert_metrics = pd.read_csv(r"C:\Users\sivan\Projects\intelligent-supply-demand-decision-ai\evaluation\data\processed\alert_performance_metrics.csv")
business_metrics = pd.read_csv(r"C:\Users\sivan\Projects\intelligent-supply-demand-decision-ai\evaluation\data\processed\business_impact_metrics.csv")

# -------------------------------
# Health Check
# -------------------------------
@app.get("/")
def home():
    return {"status": "Supply–Demand Decision AI is running"}

# -------------------------------
# Forecast Metrics
# -------------------------------
@app.get("/forecast/metrics")
def get_forecast_metrics():
    return forecast_metrics.to_dict(orient="records")

# -------------------------------
# Stockout Alerts
# -------------------------------
@app.get("/alerts/stockout")
def get_stockout_alerts():
    return stockout_alerts.to_dict(orient="records")

# -------------------------------
# Overstock Alerts
# -------------------------------
@app.get("/alerts/overstock")
def get_overstock_alerts():
    return overstock_alerts.to_dict(orient="records")

# -------------------------------
# Alert Performance
# -------------------------------
@app.get("/alerts/performance")
def get_alert_performance():
    return alert_metrics.to_dict(orient="records")

# -------------------------------
# Business Impact
# -------------------------------
@app.get("/business/impact")
def get_business_impact():
    return business_metrics.to_dict(orient="records")

# -------------------------------
# Query by Store & Product
# -------------------------------
@app.get("/alerts/{store_id}/{product_id}")
def get_alert_for_sku(store_id: str, product_id: str):
    stockout = stockout_alerts[
        (stockout_alerts["Store ID"] == store_id) &
        (stockout_alerts["Product ID"] == product_id)
    ]
    overstock = overstock_alerts[
        (overstock_alerts["Store ID"] == store_id) &
        (overstock_alerts["Product ID"] == product_id)
    ]

    return {
        "stockout_risk": stockout.to_dict(orient="records"),
        "overstock_risk": overstock.to_dict(orient="records")
    }
