import streamlit as st
import pandas as pd
import numpy as np
import requests
from datetime import date, timedelta
import plotly.express as px
import statsmodels.api as sm

# ML関連
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# LightGBMのインポート試行
try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

st.set_page_config(page_title="Disney Dash v2", layout="wide")

# ================================================================
# データ読み込み & 天気API関数
# ================================================================

@st.cache_data
def load_disney_data(file_path):
    df = pd.read_csv(file_path)
    df['date'] = pd.to_datetime(df['date'])
    return df

@st.cache_data
def get_weather_data(lat, lon, start_date, end_date):
    """過去から今日までの天気を取得"""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date.strftime('%Y-%m-%d'),
        "end_date": end_date.strftime('%Y-%m-%d'),
        "daily": ["temperature_2m_max", "precipitation_sum"],
        "timezone": "Asia/Tokyo"
    }
    # 終了日が今日以降の場合は予測APIに切り替えが必要な場合があるが、
    # Open-Meteoのarchiveは前日まで対応。今日はforecast APIから取得。
    res = requests.get(url, params=params).json()
    if "daily" in res:
        df_w = pd.DataFrame(res["daily"])
        df_w["time"] = pd.to_datetime(df_w["time"])
        return df_w
    return None

def get_today_forecast(lat, lon):
    """今日の最高気温を予測APIから取得"""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "temperature_2m_max",
        "timezone": "Asia/Tokyo",
        "forecast_days": 1
    }
    try:
        res = requests.get(url, params=params).json()
        return res["daily"]["temperature_2m_max"][0]
    except:
        return 20.0 # 取得失敗時のデフォルト値

# ================================================================
# サイドバー設定
# ================================================================
st.sidebar.header("🛠️ システム設定")
lat, lon = 35.632896, 139.880394 # TDR座標

# データ読み込み
disney_df = load_disney_data("disney.csv")
min_date = disney_df['date'].min().date()
max_date = disney_df['date'].max().date()

start_d = st.sidebar.date_input("分析開始日", min_date)
end_d = st.sidebar.date_input("分析終了日", date.today())

# 今日の気温を事前取得
today_temp = get_today_forecast(lat, lon)

# 天気データ取得とマージ
weather_df = get_weather_data(lat, lon, start_d, end_d)

if weather_df is not None:
    merged = pd.merge(disney_df, weather_df, left_on="date", right_on="time", how="inner")
    # 特徴量エンジニアリング
    merged["weekday"] = merged["date"].dt.weekday
    merged["month"] = merged["date"].dt.month
    merged["day_of_year"] = merged["date"].dt.dayofyear
else:
    merged = None
    st.error("天気データの取得に失敗しました。")
    
    
    # ================================================================
# 予測エンジン（パーク別学習）
# ================================================================
def train_model(df, park_name):
    # パークでフィルタリング
    target_df = df[df["park"] == park_name].dropna(subset=["waitingtime", "temperature_2m_max"])
    if len(target_df) < 10:
        return None, None
    
    features = ["temperature_2m_max", "weekday", "month", "day_of_year"]
    X = target_df[features]
    y = target_df["waitingtime"]
    
    if HAS_LGB:
        model = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.1, random_state=42, verbose=-1)
    else:
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        
    model.fit(X, y)
    
    # 簡易精度検証
    preds = model.predict(X)
    mae = mean_absolute_error(y, preds)
    return model, mae

# ================================================================
# メイン表示エリア
# ================================================================
st.title("🎢 Disney Waiting Time Predictor")

if merged is not None:
    tab1, tab2, tab3 = st.tabs(["📊 過去分析", "🔮 待ち時間予測", "📋 データ確認"])
    
    with tab1:
        st.subheader("気温と待ち時間の相関")
        fig = px.scatter(merged, x="temperature_2m_max", y="waitingtime", color="park",
                         trendline="ols", title="最高気温 vs 待ち時間")
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.header("未来の混雑を予測する")
        
        c1, c2 = st.columns(2)
        with c1:
            st.info("💡 条件を設定してください")
            p_park = st.selectbox("対象パーク", ["Land", "Sea"])
            p_mode = st.radio("予測対象", ["今日（自動取得）", "特定の日付を指定"])
            
            if p_mode == "今日（自動取得）":
                p_date = date.today()
                p_temp = today_temp
                st.write(f"**今日の日付:** {p_date}")
                st.write(f"**予想最高気温:** {p_temp} ℃")
            else:
                p_date = st.date_input("予測したい日", date.today() + timedelta(days=1))
                p_temp = st.slider("予想気温 (℃)", -5, 40, int(today_temp))
        
        with c2:
            st.success("🎯 予測結果")
            model, mae = train_model(merged, p_park)
            
            if model:
                # 入力データ作成
                input_data = pd.DataFrame({
                    "temperature_2m_max": [p_temp],
                    "weekday": [p_date.weekday()],
                    "month": [p_date.month],
                    "day_of_year": [pd.to_datetime(p_date).dayofyear]
                })
                
                prediction = model.predict(input_data)[0]
                
                st.metric(label=f"{p_park} 予測待ち時間", value=f"{int(prediction)} 分")
                st.write(f"モデル精度 (MAE): 約 {mae:.1f} 分")
                st.caption(f"使用アルゴリズム: {'LightGBM' if HAS_LGB else 'Random Forest'}")
                
                # 混雑度のアドバイス
                if prediction > 80:
                    st.warning("⚠️ かなりの混雑が予想されます。人気アトラクションは早めに！")
                elif prediction < 40:
                    st.info("✨ 比較的空いている予想です。快適に過ごせそうです。")
            else:
                st.error("十分な学習データがありません。期間を広げてください。")

    with tab3:
        st.dataframe(merged.sort_values("date", ascending=False))

# ================================================================
# LightGBM 未インストール時の警告表示
# ================================================================
if not HAS_LGB:
    st.sidebar.warning("⚠️ LightGBMがインストールされていません。RandomForestで代用しています。`pip install lightgbm` を実行してください。")
    
    
    