# app.py (完全版：元のコードに差し替え)
import streamlit as st
import pandas as pd
import numpy as np
import requests
from datetime import date, timedelta
import plotly.express as px
import statsmodels.api as sm


# ML
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

# Try import lightgbm
try:
    import lightgbm as lgb
    HAS_LGB = True
except Exception:
    HAS_LGB = False
    
    
st.set_page_config(page_title="Disney Resort Dashboard", layout="wide")

st.title("🎢 ディズニーリゾート — 気温・天候 × 待ち時間ダッシュボード")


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
# サイドバー設定（UI改良）
# ================================================================
st.sidebar.header("設定")
#ここからはapp_7.py
# 観測地点（東京ディズニーリゾート）
lat_default = 35.632896
lon_default = 139.880394
lat = st.sidebar.number_input("緯度 (lat)", value=float(lat_default), format="%.6f")
lon = st.sidebar.number_input("経度 (lon)", value=float(lon_default), format="%.6f")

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
    
    #ここまではapp_7.py
# 日付範囲
today = date.today()
default_start = (today - timedelta(days=365)).replace(day=1)
start_date = st.sidebar.date_input("開始日", default_start)
end_date = st.sidebar.date_input("終了日", today)
if start_date > end_date:
    st.sidebar.error("開始日は終了日より前にしてください。")

# パーク選択
park_choice = st.sidebar.selectbox("パーク", ["両方 (Land & Sea)", "Land", "Sea"])

# モデル設定
st.sidebar.markdown("### 予測モデル設定")
use_model = st.sidebar.selectbox("モデルを選択", ["Auto (比較)", "RandomForest", "LightGBM" if HAS_LGB else "RandomForest"])
rf_n_estimators = st.sidebar.slider("RF: 木の数 (n_estimators)", 50, 500, 150, step=50)
rf_max_depth = st.sidebar.slider("RF: max_depth (0 = None)", 0, 30, 8)
if rf_max_depth == 0:
    rf_max_depth = None

# 予測期間（将来日数）
future_days = st.sidebar.slider("未来予測日数", 1, 30, 14)

# シミュレーション（将来気象を手動で調整）
st.sidebar.markdown("### 将来気象シナリオ（シミュレーション）")
sim_temp_avg = st.sidebar.number_input("将来想定 気温平均 (°C)", value=20.0, format="%.1f")
sim_precip = st.sidebar.number_input("将来想定 降水量 (mm)", value=0.0, format="%.1f")

# オプションチェック
show_temp = st.sidebar.checkbox("気温（最高・最低）を表示", True)
show_rain = st.sidebar.checkbox("降水量を表示", True)
show_wait = st.sidebar.checkbox("待ち時間を表示", True)
show_heatmap = st.sidebar.checkbox("ヒートマップを表示", True)


  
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
# 関数：気象データ取得
# ================================================================
@st.cache_data(ttl=3600)
def fetch_weather(lat, lon, start_iso, end_iso):
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_iso,
        "end_date": end_iso,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "timezone": "Asia/Tokyo"
    }
    try:
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        jr = r.json()
        df = pd.DataFrame({
            "date": pd.to_datetime(jr["daily"]["time"]).date,
            "temp_max": jr["daily"]["temperature_2m_max"],
            "temp_min": jr["daily"]["temperature_2m_min"],
            "precip": jr["daily"]["precipitation_sum"]
        })
        return df
    except Exception as e:
        st.error(f"気象データ取得エラー：{e}")
        return None

# ================================================================
# 関数：CSV 読み込み（あなたの仕様に完全対応）
# ================================================================
def load_wait_csv(file):
    df = pd.read_csv(file)

    required = ["date", "park", "waitingtime"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"CSV に必要な列 {required} がありません。")

    # 日付 2024/12/1 → datetime
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    if df["date"].isna().any():
        raise ValueError("date 列の変換に失敗しました（YYYY/MM/DD を推奨）")

    # 待ち時間数値化
    df["waitingtime"] = pd.to_numeric(df["waitingtime"], errors="coerce")
    if df["waitingtime"].isna().any():
        raise ValueError("waitingtime 列に数値以外が含まれています")

    return df

# ================================================================
# データ読み込み

# ================================================================
# データ読み込み（同フォルダの CSV を使用）
# ================================================================
CSV_PATH = "disney.csv"  # ← 同フォルダのCSV名

wait_df = None
try:
    wait_df = load_wait_csv(CSV_PATH)
    st.success(f"CSV 読み込み完了：{CSV_PATH}")

    # パークフィルタ
    if park_choice == "Land":
        wait_df = wait_df[wait_df["park"] == "Land"]
    elif park_choice == "Sea":
        wait_df = wait_df[wait_df["park"] == "Sea"]

except FileNotFoundError:
    st.error(f"CSVファイルが見つかりません: {CSV_PATH}")
    st.stop()
except Exception as e:
    st.error(f"CSV 読み込みエラー: {e}")
    st.stop()


# ===============================================================
# ================================================================
# 気象データ取得
# ================================================================
start_iso = start_date.isoformat()
end_iso = end_date.isoformat()
weather_df = fetch_weather(lat, lon, start_iso, end_iso)

# ================================================================
# データ結合（気象 × 待ち時間）
# ================================================================
if wait_df is not None and weather_df is not None:
    merged = pd.merge(weather_df, wait_df, on="date", how="left")
else:
    merged = None

# ================================================================
# ダッシュボード上部 KPI
# ================================================================
if merged is not None:
    st.markdown("## 概要")
    col1, col2, col3, col4 = st.columns(4)
    valid_wait = merged["waitingtime"].dropna()
    col1.metric("データ期間 (start→end)", f"{start_date} → {end_date}")
    col2.metric("平均待ち時間 (分)", f"{valid_wait.mean():.1f}" if len(valid_wait) > 0 else "N/A")
    col3.metric("最大待ち時間 (分)", f"{valid_wait.max():.0f}" if len(valid_wait) > 0 else "N/A")
    col4.metric("観測日数", f"{merged['date'].nunique()} 日")

# ================================================================
# 可視化（気象・待ち時間）
# ================================================================
if merged is not None:

    st.markdown("## 📈 時系列チャート（気温・降水量・待ち時間）")

    fig = px.line(merged, x="date", y=[])

    if show_temp:
        fig.add_scatter(x=merged["date"], y=merged["temp_max"], mode="lines+markers",
                        name="最高気温 (°C)", yaxis="y1")
        fig.add_scatter(x=merged["date"], y=merged["temp_min"], mode="lines+markers",
                        name="最低気温 (°C)", yaxis="y1")

    if show_rain:
        fig.add_bar(x=merged["date"], y=merged["precip"],
                    name="降水量 (mm)", opacity=0.4, yaxis="y2")

    if show_wait:
        fig.add_scatter(x=merged["date"], y=merged["waitingtime"], mode="lines+markers",
                        name="待ち時間 (分)", yaxis="y3")

    fig.update_layout(
        xaxis=dict(rangeslider=dict(visible=True)),
        yaxis=dict(title="気温 (°C)", side="left"),
        yaxis2=dict(title="降水量 (mm)", overlaying="y", side="right", position=0.95),
        yaxis3=dict(title="待ち時間 (分)", overlaying="y", side="right", position=1.0),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=50, b=20)
    )

    st.plotly_chart(fig, use_container_width=True)

    # -----------------------------------------------------------
    # パーク別待ち時間グラフ
    # -----------------------------------------------------------
    st.markdown("## 🎡 パーク別：待ち時間推移（Land / Sea）")

    fig_wait = px.line(
        wait_df,
        x="date",
        y="waitingtime",
        color="park",
        markers=True,
        title="パーク別 待ち時間推移"
    )
    st.plotly_chart(fig_wait, use_container_width=True)

    # -----------------------------------------------------------
    # ヒートマップ
    # -----------------------------------------------------------
    if show_heatmap:
        st.markdown("## 🔥 ヒートマップ（待ち時間）")
        tmp = wait_df.copy()
        tmp["date"] = pd.to_datetime(tmp["date"])
        tmp["month"] = tmp["date"].dt.month
        tmp["day"] = tmp["date"].dt.day

        pivot = tmp.pivot_table(index="month", columns="day", values="waitingtime", aggfunc="mean")
        fig_h = px.imshow(
            pivot,
            aspect="auto",
            origin="lower",
            labels=dict(x="日", y="月", color="待ち時間（分）"),
            color_continuous_scale="OrRd"
        )
        st.plotly_chart(fig_h, use_container_width=True)

# ================================================================
# ML：特徴量作成関数
# ================================================================
def prepare_features(df):
    dfc = df.copy()
    dfc = dfc.sort_values("date")
    dfc["temp_avg"] = (dfc["temp_max"] + dfc["temp_min"]) / 2
    dfc["weekday"] = pd.to_datetime(dfc["date"]).dt.weekday
    dfc["dayofyear"] = pd.to_datetime(dfc["date"]).dt.dayofyear
    dfc["waiting_yesterday"] = dfc["waitingtime"].shift(1)
    # 7日ローリング
    dfc["wait_roll7"] = dfc["waitingtime"].rolling(7, min_periods=1).mean().shift(1)
    # 欠損処理（必要なら）
    return dfc

# ================================================================
# ML：モデル学習・評価・予測
# ================================================================
if merged is not None and "waitingtime" in merged.columns:

    st.markdown("## 🔮 高性能混雑予測（RandomForest / LightGBM）")

    # 準備
    df_ml = merged.copy()
    df_ml = prepare_features(df_ml)
    df_train = df_ml.dropna(subset=["waitingtime", "waiting_yesterday"])  # 欠損のある先頭を除外

    # 必要なカラム
    features = ["temp_avg", "precip", "waiting_yesterday", "wait_roll7", "weekday", "dayofyear"]
    available_features = [c for c in features if c in df_train.columns]

    if len(df_train) < 20:
        st.warning("モデル学習には十分なデータが必要です（最低20日推奨）。データを追加してください。")
    else:
        X = df_train[available_features].fillna(0)
        y = df_train["waitingtime"]

        # train/test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

        models_results = {}

        # RandomForest
        rf = RandomForestRegressor(n_estimators=rf_n_estimators, max_depth=rf_max_depth, random_state=42)
        rf.fit(X_train, y_train)
        y_pred_rf = rf.predict(X_test)
        mae_rf = mean_absolute_error(y_test, y_pred_rf)
        models_results["RandomForest"] = {"model": rf, "mae": mae_rf, "pred": y_pred_rf}

        # LightGBM（可能なら）
        if HAS_LGB:
            lgb_train = lgb.LGBMRegressor(n_estimators=200, random_state=42)
            lgb_train.fit(X_train, y_train)
            y_pred_lgb = lgb_train.predict(X_test)
            mae_lgb = mean_absolute_error(y_test, y_pred_lgb)
            models_results["LightGBM"] = {"model": lgb_train, "mae": mae_lgb, "pred": y_pred_lgb}
        else:
            st.info("lightgbm がインストールされていません。LightGBM は利用できません（RandomForest のみ実行）。")

        # LinearRegression baseline
        lr = LinearRegression()
        lr.fit(X_train, y_train)
        y_pred_lr = lr.predict(X_test)
        mae_lr = mean_absolute_error(y_test, y_pred_lr)
        models_results["LinearRegression"] = {"model": lr, "mae": mae_lr, "pred": y_pred_lr}

        # 比較表示（表）
        results_df = pd.DataFrame([
            {"model": k, "MAE": v["mae"]} for k, v in models_results.items()
        ]).sort_values("MAE")
        st.table(results_df.set_index("model"))

        # 自動選択 or サイドバー選択
        chosen_model_name = use_model
        if use_model == "Auto (比較)":
            chosen_model_name = results_df.iloc[0]["model"]  # MAE 小さい方

        if chosen_model_name not in models_results:
            # fallback if user selected LightGBM but not available
            chosen_model_name = "RandomForest"

        chosen = models_results[chosen_model_name]["model"]
        chosen_mae = models_results[chosen_model_name]["mae"]

        st.success(f"採用モデル：**{chosen_model_name}**（検証 MAE：{chosen_mae:.1f} 分）")

        # 実測 vs 予測 プロット（テスト区間）
        test_dates = df_train.loc[X_test.index, "date"]
        df_test_plot = pd.DataFrame({
            "date": test_dates,
            "actual": y_test.values,
            "pred": models_results[chosen_model_name]["pred"]
        })

        fig_cmp = px.line(df_test_plot, x="date", y=["actual", "pred"],
                          labels={"value": "待ち時間(分)", "variable": "系列"},
                          title="実測 vs 予測 (テスト区間)")
        st.plotly_chart(fig_cmp, use_container_width=True)

        # 特徴量重要度
        st.subheader("特徴量重要度")
        if chosen_model_name == "RandomForest":
            imp = pd.Series(chosen.feature_importances_, index=available_features).sort_values(ascending=False)
            imp_df = imp.reset_index()
            imp_df.columns = ["feature", "importance"]
            fig_imp = px.bar(imp_df, x="importance", y="feature", orientation="h", title="RandomForest: Feature Importance")
            st.plotly_chart(fig_imp, use_container_width=True)
        elif chosen_model_name == "LightGBM" and HAS_LGB:
            imp = pd.Series(chosen.feature_importances_, index=available_features).sort_values(ascending=False)
            imp_df = imp.reset_index()
            imp_df.columns = ["feature", "importance"]
            fig_imp = px.bar(imp_df, x="importance", y="feature", orientation="h", title="LightGBM: Feature Importance")
            st.plotly_chart(fig_imp, use_container_width=True)
        else:
            st.write("線形回帰等のモデルは係数で重要度を確認してください。")
            coef = pd.Series(chosen.coef_, index=available_features).sort_values(key=abs, ascending=False)
            coef_df = coef.reset_index()
            coef_df.columns = ["feature", "coef"]
            st.table(coef_df)

        # -------------------------------------------------------
        # 将来予測（future_days） - 簡易シミュレーション
        # -------------------------------------------------------
        st.markdown("### 将来予測（シミュレーション）")
        last_row = df_train.iloc[-1]
        prev_wait = last_row["waitingtime"]

        future_list = []
        for i in range(future_days):
            d = (pd.to_datetime(df_train["date"].max()) + pd.Timedelta(days=i+1)).date()
            # シンプル方針：ユーザーが入力した sim_temp_avg / sim_precip を使用
            temp_avg = sim_temp_avg
            precip = sim_precip
            Xf = pd.DataFrame([{
                "temp_avg": temp_avg,
                "precip": precip,
                "waiting_yesterday": prev_wait,
                "wait_roll7": df_train["wait_roll7"].iloc[-1] if "wait_roll7" in df_train else prev_wait,
                "weekday": d.weekday(),
                "dayofyear": pd.to_datetime(d).dayofyear
            }])
            # Ensure columns order
            Xf = Xf[available_features].fillna(0)
            y_f = chosen.predict(Xf)[0]
            future_list.append({"date": d, "pred_wait": y_f})
            prev_wait = y_f

        future_df = pd.DataFrame(future_list)

        fig_future = px.line(future_df, x="date", y="pred_wait",
                             title=f"📈 未来 {future_days} 日間の混雑予測（シンプルシナリオ）",
                             markers=True)
        fig_future.update_yaxes(title="予測待ち時間（分）")
        st.plotly_chart(fig_future, use_container_width=True)

        # ダウンロード可能にする
        csv_future = future_df.to_csv(index=False).encode("utf-8")
        st.download_button("未来予測ダウンロード (CSV)", data=csv_future,
                           file_name="disney_future_prediction.csv", mime="text/csv")

# ================================================================
# CSVダウンロード（元の結合データ）
# ================================================================
if merged is not None:
    st.markdown("## 💾 データダウンロード")
    csv_bytes = merged.to_csv(index=False).encode("utf-8")
    st.download_button("ダウンロード（結合データ CSV）", data=csv_bytes,
                       file_name="disney_weather_wait.csv", mime="text/csv")

st.markdown("---")
st.caption("※ 待ち時間データはアップロードされた CSV をそのまま使用しています。")