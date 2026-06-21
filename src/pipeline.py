"""
E-commerce Revenue Forecasting Pipeline
Runs daily via GitHub Actions to refresh forecast and anomaly outputs.
"""

import pandas as pd
import numpy as np
import warnings
import os
import logging
from datetime import datetime
from prophet import Prophet
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')

# -- Configuration ------------------------------------------------------------

BASE      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR  = os.path.join(BASE, 'data')
LOG_FILE  = os.path.join(DATA_DIR, 'pipeline_log.txt')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)s  %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE, encoding='utf-8'),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)

# -- Step 1: Load cleaned daily revenue ---------------------------------------

def load_data():
    path = os.path.join(DATA_DIR, 'daily_revenue.csv')
    df   = pd.read_csv(path, parse_dates=['ds'])
    df   = df.sort_values('ds').reset_index(drop=True)
    log.info(f"Data loaded: {len(df)} days "
             f"({df['ds'].min().date()} to {df['ds'].max().date()})")
    return df

# -- Step 2: Run Prophet forecast ---------------------------------------------

def run_forecast(df, periods=30):
    log.info("Fitting Prophet model...")

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode='multiplicative',
        changepoint_prior_scale=0.05,
        interval_width=0.95
    )
    model.add_country_holidays(country_name='UK')
    model.fit(df)

    future   = model.make_future_dataframe(periods=periods, freq='D')
    forecast = model.predict(future)

    out = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
    out.columns = ['Date', 'Forecast', 'Lower_95', 'Upper_95']
    out['Forecast']  = out['Forecast'].clip(lower=0).round(2)
    out['Lower_95']  = out['Lower_95'].clip(lower=0).round(2)
    out['Upper_95']  = out['Upper_95'].clip(lower=0).round(2)

    path = os.path.join(DATA_DIR, 'prophet_forecast.csv')
    out.to_csv(path, index=False)
    log.info(f"Forecast saved: {len(out)} rows -> {path}")
    return out

# -- Step 3: Run anomaly detection --------------------------------------------

def run_anomaly_detection(df):
    log.info("Running anomaly detection...")

    df = df.copy()
    df['rolling_7_mean']  = df['y'].rolling(7,  min_periods=1).mean()
    df['rolling_30_mean'] = df['y'].rolling(30, min_periods=1).mean()
    df['deviation_7']     = df['y'] - df['rolling_7_mean']
    df['deviation_30']    = df['y'] - df['rolling_30_mean']
    df['pct_change']      = df['y'].pct_change().fillna(0)
    df['dayofweek']       = df['ds'].dt.dayofweek

    features = [
        'y', 'rolling_7_mean', 'rolling_30_mean',
        'deviation_7', 'deviation_30', 'pct_change', 'dayofweek'
    ]

    X        = StandardScaler().fit_transform(df[features].values)
    iso      = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
    df['anomaly']       = iso.fit_predict(X)
    df['anomaly_score'] = iso.decision_function(X).round(4)
    df['anomaly']       = df['anomaly'].apply(lambda x: 1 if x == -1 else 0)
    df['anomaly_type']  = df.apply(
        lambda r: 'spike' if r['anomaly'] == 1 and r['deviation_30'] > 0
        else ('dip' if r['anomaly'] == 1 else 'normal'),
        axis=1
    )

    anomaly_log = df[df['anomaly'] == 1][[
        'ds', 'y', 'anomaly_type', 'rolling_30_mean',
        'deviation_30', 'pct_change', 'anomaly_score'
    ]].copy()

    anomaly_log.columns = [
        'Date', 'Revenue', 'Type', 'Rolling_30_Mean',
        'Deviation_from_Mean', 'Day_over_Day_Change_Pct', 'Anomaly_Score'
    ]
    anomaly_log['Day_over_Day_Change_Pct'] = (
        anomaly_log['Day_over_Day_Change_Pct'] * 100
    ).round(2)

    path = os.path.join(DATA_DIR, 'anomaly_log.csv')
    anomaly_log.to_csv(path, index=False)
    log.info(f"Anomalies detected: {len(anomaly_log)} flagged days -> {path}")
    return anomaly_log

# -- Step 4: Write pipeline run summary ---------------------------------------

def write_summary(df, forecast, anomaly_log):
    summary = {
        'run_timestamp'        : datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'total_days'           : len(df),
        'date_from'            : str(df['ds'].min().date()),
        'date_to'              : str(df['ds'].max().date()),
        'avg_daily_revenue'    : round(df['y'].mean(), 2),
        'max_daily_revenue'    : round(df['y'].max(), 2),
        'forecast_days_ahead'  : 30,
        'forecast_next_7_avg'  : round(forecast.tail(30).head(7)['Forecast'].mean(), 2),
        'anomalies_total'      : len(anomaly_log),
        'anomalies_spikes'     : len(anomaly_log[anomaly_log['Type'] == 'spike']),
        'anomalies_dips'       : len(anomaly_log[anomaly_log['Type'] == 'dip']),
    }

    summary_df = pd.DataFrame([summary]).T.reset_index()
    summary_df.columns = ['Metric', 'Value']

    path = os.path.join(DATA_DIR, 'pipeline_summary.csv')
    summary_df.to_csv(path, index=False)

    log.info("Pipeline summary:")
    for _, row in summary_df.iterrows():
        log.info(f"  {row['Metric']:<30} {row['Value']}")

    return summary

# -- Main ---------------------------------------------------------------------

if __name__ == '__main__':
    log.info("=" * 55)
    log.info("PIPELINE START")
    log.info("=" * 55)

    df          = load_data()
    forecast    = run_forecast(df, periods=30)
    anomaly_log = run_anomaly_detection(df)
    summary     = write_summary(df, forecast, anomaly_log)

    log.info("=" * 55)
    log.info("PIPELINE COMPLETE")
    log.info("=" * 55)