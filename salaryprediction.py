# -*- coding: utf-8 -*-
"""
AI 직무 연봉 예측 웹서비스
실행:
    pip install -r requirements.txt
    streamlit run salaryprediction.py

주의:
- annual_salary_usd는 연속형 수치이므로 Logistic Regression(로지스틱 회귀분석)이 아니라
  Linear Regression(선형 회귀분석)을 사용합니다.
- salary_min_usd, salary_max_usd, salary_tier는 목표 연봉에서 직접 파생/밀접하게
  연결된 변수이므로 기본 Feature Selection에서 제외하여 데이터 누출을 방지합니다.
"""

import io
import os
import warnings
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore")

# -------------------------------------------------------------------
# 0. 페이지 기본 설정 및 공통 스타일
# -------------------------------------------------------------------
st.set_page_config(
    page_title="AI 직무 연봉 예측",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-title {font-size: 2.1rem; font-weight: 800; color: #243B64;}
    .sub-title {font-size: 1.05rem; color: #64748b;}
    div[data-testid="stMetric"] {
        background: #F5F7FB; border: 1px solid #E5EAF2;
        padding: 12px; border-radius: 12px;
    }
    .stButton button {border-radius: 8px; font-weight: 600;}
</style>
""", unsafe_allow_html=True)

TARGET_DEFAULT = "annual_salary_usd"
LEAKAGE_COLUMNS = ["salary_min_usd", "salary_max_usd", "salary_tier"]
ID_COLUMNS = ["job_id"]

# session_state에 원본/현재 데이터와 분석 결과를 보관하므로 페이지 이동 후에도 유지됩니다.
DEFAULTS = {
    "df": None,
    "source_name": None,
    "processed": False,
    "outlier_done": False,
    "selected_target": TARGET_DEFAULT,
    "selected_features": None,
    "split_done": False,
    "X_train": None, "X_valid": None, "y_train": None, "y_valid": None,
    "split_ratio": "8:2",
    "model_results": {},
    "model_predictions": {},
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


def reset_model_state():
    """데이터/Feature 변경 시 기존 분할 및 모델 결과를 초기화합니다."""
    st.session_state.split_done = False
    st.session_state.X_train = st.session_state.X_valid = None
    st.session_state.y_train = st.session_state.y_valid = None
    st.session_state.model_results = {}
    st.session_state.model_predictions = {}


def get_df():
    return st.session_state.df


def numeric_cols(df):
    return df.select_dtypes(include=np.number).columns.tolist()


def categorical_cols(df):
    return df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()


def money(value):
    return f"${value:,.0f}" if pd.notna(value) else "N/A"


def metric_values(y_true, y_pred):
    """ME/MPE는 실제값-예측값 기준으로 계산합니다."""
    actual = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    err = actual - pred
    nonzero = actual != 0
    me = float(np.mean(err))
    rmse = float(np.sqrt(mean_squared_error(actual, pred)))
    mae = float(mean_absolute_error(actual, pred))
    mpe = float(np.mean(err[nonzero] / actual[nonzero]) * 100) if nonzero.any() else np.nan
    mape = float(np.mean(np.abs(err[nonzero] / actual[nonzero])) * 100) if nonzero.any() else np.nan
    return {"ME": me, "RMSE": rmse, "MAE": mae, "MPE(%)": mpe, "MAPE(%)": mape}


def show_metrics(metrics):
    cols = st.columns(5)
    for col, (name, value) in zip(cols, metrics.items()):
        col.metric(name, f"{value:,.3f}" if pd.notna(value) else "N/A")


def download_figure(fig, filename, key):
    """그래프 PNG 다운로드. Kaleido 미설치 시 HTML 다운로드를 대안으로 제공합니다."""
    try:
        png = fig.to_image(format="png", width=1400, height=900, scale=2)
        st.download_button("🖼️ 그래프 PNG 다운로드", png, file_name=filename,
                           mime="image/png", key=f"{key}_png")
    except Exception:
        st.caption("PNG 저장을 위해 requirements.txt의 kaleido 설치가 필요합니다.")
    html = fig.to_html(include_plotlyjs="cdn").encode("utf-8")
    st.download_button("🌐 그래프 HTML 다운로드", html,
                       file_name=filename.replace(".png", ".html"),
                       mime="text/html", key=f"{key}_html")


def show_plot(fig, key, filename):
    st.plotly_chart(fig, use_container_width=True, key=f"{key}_plot",
                    config={"displaylogo": False, "responsive": True,
                            "toImageButtonOptions": {"format": "png", "filename": key}})
    download_figure(fig, filename, key)


def make_preprocessor(X):
    """수치형 결측치 대체/표준화, 범주형 결측치 대체/원-핫 인코딩."""
    nums = X.select_dtypes(include=np.number).columns.tolist()
    cats = [c for c in X.columns if c not in nums]
    transformers = []
    if nums:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("num", num_pipe, nums))
    if cats:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("cat", cat_pipe, cats))
    return ColumnTransformer(transformers, remainder="drop")


def prepare_model_data(X):
    """모델 입력에 필요한 기본 정리. 문자열 결측은 파이프라인에서 처리합니다."""
    X = X.copy()
    # 스킬 목록은 pipe 구분 문자열로 제공되므로, 선택된 경우 각 스킬을 독립된 이진 변수로 확장
    if "required_skills" in X.columns:
        skills = X["required_skills"].fillna("").astype(str).str.split("|")
        vocab = sorted({s.strip() for row in skills for s in row if s.strip()})
        for skill in vocab:
            col = "skill__" + skill.replace(" ", "_").replace("/", "_")
            X[col] = skills.apply(lambda row: int(skill in [s.strip() for s in row]))
        X = X.drop(columns=["required_skills"])
    return X


def make_model_pipeline(model, X):
    return Pipeline([("preprocess", make_preprocessor(X)), ("model", model)])


def load_uploaded_file(uploaded):
    name = uploaded.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded)
    if name.endswith(".parquet"):
        return pd.read_parquet(uploaded)
    raise ValueError("CSV, Excel(xlsx/xls), Parquet 파일만 지원합니다.")


# -------------------------------------------------------------------
# 1. 사이드바 메뉴 및 상태
# -------------------------------------------------------------------
st.sidebar.title("💼 AI Salary Lab")
page = st.sidebar.radio(
    "페이지 메뉴",
    ["메인 메뉴", "데이터 탐색", "데이터 전처리", "데이터 분할", "모델 학습", "결과 분석"],
)
st.sidebar.divider()
if get_df() is None:
    st.sidebar.info("데이터가 업로드되지 않았습니다.")
else:
    d = get_df()
    st.sidebar.success(f"데이터 유지 중 · {len(d):,}행 × {len(d.columns):,}열")
    missing_now = int(d.isna().sum().sum())
    st.sidebar.write(f"결측치: {missing_now:,}개" if missing_now else "결측치 처리 완료 · 현재 0개")
    st.sidebar.write("이상치 처리 완료" if st.session_state.outlier_done else "이상치 미처리")
    st.sidebar.caption(f"파일: {st.session_state.source_name or '데이터'}")
    if st.sidebar.button("현재 데이터 초기화", use_container_width=True):
        for k, v in DEFAULTS.items():
            st.session_state[k] = v
        st.rerun()


# -------------------------------------------------------------------
# PAGE 1. 메인 메뉴
# -------------------------------------------------------------------
if page == "메인 메뉴":
    st.markdown('<div class="main-title">💼 AI 직무 연봉 예측 플랫폼</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">AI/ML 직무 시장 데이터를 탐색하고 회귀 모델을 학습·비교하는 분석 서비스</div>', unsafe_allow_html=True)
    st.write("")
    st.subheader("1. 데이터 파일 업로드")
    uploaded = st.file_uploader("CSV, Excel 또는 Parquet 파일을 선택하세요.",
                                type=["csv", "xlsx", "xls", "parquet"])
    if uploaded is not None:
        try:
            new_df = load_uploaded_file(uploaded)
            if TARGET_DEFAULT not in new_df.columns:
                st.error(f"필수 목표변수 '{TARGET_DEFAULT}'가 파일에 없습니다.")
            else:
                # 새 파일이 선택된 경우에만 기존 분석 결과 초기화
                if st.session_state.source_name != uploaded.name:
                    st.session_state.df = new_df.copy()
                    st.session_state.source_name = uploaded.name
                    st.session_state.processed = False
                    st.session_state.outlier_done = False
                    st.session_state.selected_features = None
                    reset_model_state()
                st.success(f"업로드 완료: {uploaded.name}")
        except Exception as e:
            st.error(f"파일을 읽는 중 오류가 발생했습니다: {e}")

    df = get_df()
    if df is not None:
        st.divider()
        st.subheader("2. 데이터 미리보기")
        c1, c2, c3 = st.columns(3)
        c1.metric("행 수", f"{len(df):,}")
        c2.metric("열 수", f"{len(df.columns):,}")
        c3.metric("전체 결측치", f"{df.isna().sum().sum():,}")
        st.dataframe(df.head(20), use_container_width=True)
        st.subheader("3. 전체 변수 기술 통계량")
        st.dataframe(df.describe(include="all").T, use_container_width=True)
        st.download_button("기술 통계량 CSV 다운로드",
                           df.describe(include="all").T.to_csv().encode("utf-8-sig"),
                           "descriptive_statistics.csv", "text/csv")
    else:
        st.info("먼저 위에서 데이터 파일을 업로드하세요. 업로드된 데이터는 다른 메뉴로 이동해도 유지됩니다.")
    with st.expander("서비스 사용 순서"):
        st.markdown("1. 메인 메뉴에서 데이터 업로드 → 2. 데이터 탐색 → 3. 데이터 전처리 → "
                    "4. Feature Selection 및 데이터 분할 → 5. 모델 학습 → 6. 결과 분석")


# -------------------------------------------------------------------
# PAGE 2. 데이터 탐색
# -------------------------------------------------------------------
elif page == "데이터 탐색":
    st.title("🔎 데이터 탐색")
    df = get_df()
    if df is None:
        st.warning("먼저 메인 메뉴에서 데이터를 업로드하세요.")
    else:
        st.subheader("기초 정보")
        c = st.columns(4)
        c[0].metric("행 수", f"{df.shape[0]:,}")
        c[1].metric("열 수", f"{df.shape[1]:,}")
        c[2].metric("결측치 수", f"{df.isna().sum().sum():,}")
        c[3].metric("중복 행 수", f"{df.duplicated().sum():,}")

        st.subheader("변수 정보")
        info = pd.DataFrame({
            "No.": range(1, len(df.columns) + 1),
            "변수명": df.columns,
            "데이터 타입": [str(df[c].dtype) for c in df.columns],
            "변수 구분": ["연속형/수치형" if pd.api.types.is_numeric_dtype(df[c]) else "범주형" for c in df.columns],
            "결측치 수": [int(df[c].isna().sum()) for c in df.columns],
            "결측치 비율(%)": [round(df[c].isna().mean() * 100, 2) for c in df.columns],
            "고유값 수": [int(df[c].nunique(dropna=True)) for c in df.columns],
        })
        st.dataframe(info, use_container_width=True, hide_index=True)
        type_counts = info["변수 구분"].value_counts().rename_axis("변수 유형").reset_index(name="변수 수")
        fig_type = px.pie(type_counts, names="변수 유형", values="변수 수",
                          title="변수 유형 비율", hole=0.35)
        show_plot(fig_type, "variable_type_pie", "variable_type_pie.png")

        st.divider()
        st.subheader("변수 시각화")
        all_cols = df.columns.tolist()
        chart_type = st.selectbox("① 그래프 유형을 먼저 선택하세요",
            ["히스토그램", "박스 플롯", "산점도", "막대그래프", "선그래프",
             "색상-코드화된 산점도", "다중 패널 막대그래프", "산점도 매트릭스"])
        nums, cats = numeric_cols(df), categorical_cols(df)
        st.caption("추천: 히스토그램=수치형 1개, 박스 플롯=x 범주형·y 수치형, "
                   "산점도=x/y 수치형, 막대그래프=x 범주형·y 수치형/빈도.")
        fig = None

        if chart_type == "히스토그램":
            x = st.selectbox("분포를 확인할 수치형 변수", nums, index=nums.index(TARGET_DEFAULT) if TARGET_DEFAULT in nums else 0)
            color = st.selectbox("색상 구분(선택)", ["사용 안 함"] + cats)
            fig = px.histogram(df, x=x, color=None if color == "사용 안 함" else color,
                               marginal="box", title=f"{x} 분포")
        elif chart_type == "박스 플롯":
            x = st.selectbox("X축(범주형 변수)", ["전체"] + cats)
            ys = st.multiselect("Y축(수치형 변수, 여러 개 선택 가능)", nums,
                                default=[TARGET_DEFAULT] if TARGET_DEFAULT in nums else nums[:1])
            if ys:
                long_df = df.melt(id_vars=[x] if x != "전체" else [], value_vars=ys,
                                  var_name="변수", value_name="값")
                if x == "전체":
                    fig = px.box(long_df, x="변수", y="값", color="변수", points="outliers",
                                 title="선택 변수 병렬 박스 플롯")
                else:
                    fig = px.box(df, x=x, y=ys[0], color=x, points="outliers",
                                 title=f"{ys[0]}의 그룹별 박스 플롯")
                    if len(ys) > 1:
                        st.info("범주형 X축에서는 한 번에 한 수치형 Y를 표시합니다. X축을 '전체'로 두면 여러 Y를 비교할 수 있습니다.")
        elif chart_type in ["산점도", "색상-코드화된 산점도"]:
            if len(nums) < 2:
                st.warning("산점도에는 수치형 변수가 최소 2개 필요합니다.")
            else:
                x = st.selectbox("X축(수치형)", nums, index=0)
                y_options = [v for v in nums if v != x]
                y = st.selectbox("Y축(수치형)", y_options, index=0)
                color = st.selectbox("색상 변수", ["사용 안 함"] + all_cols) if chart_type == "색상-코드화된 산점도" else "사용 안 함"
                fig = px.scatter(df, x=x, y=y, color=None if color == "사용 안 함" else color,
                                 hover_data=[c for c in ["job_title", "country"] if c in df.columns],
                                 title=f"{y} vs {x}")
        elif chart_type == "막대그래프":
            x = st.selectbox("X축(범주형 권장)", all_cols)
            y = st.selectbox("Y축(수치형, 선택하지 않으면 빈도)", ["행 개수"] + nums)
            agg = st.selectbox("집계 방식", ["평균", "합계", "중앙값", "개수"])
            if y == "행 개수":
                plot_df = df[x].value_counts().head(30).rename_axis(x).reset_index(name="행 개수")
                fig = px.bar(plot_df, x=x, y="행 개수", title=f"{x}별 행 개수(상위 30)")
            else:
                fn = {"평균": "mean", "합계": "sum", "중앙값": "median", "개수": "count"}[agg]
                plot_df = df.groupby(x, dropna=False)[y].agg(fn).reset_index().head(40)
                fig = px.bar(plot_df, x=x, y=y, title=f"{x}별 {y} {agg}")
        elif chart_type == "선그래프":
            x = st.selectbox("X축(시간/순서 변수 권장)", all_cols)
            y = st.selectbox("Y축(수치형)", nums, index=nums.index(TARGET_DEFAULT) if TARGET_DEFAULT in nums else 0)
            plot_df = df.groupby(x, dropna=False)[y].mean().reset_index().sort_values(x)
            fig = px.line(plot_df, x=x, y=y, markers=True, title=f"{x}에 따른 {y} 평균")
        elif chart_type == "다중 패널 막대그래프":
            x = st.selectbox("범주형 X축", cats if cats else all_cols)
            ys = st.multiselect("비교할 수치형 변수", nums, default=nums[:min(3, len(nums))])
            if ys:
                long_df = df.melt(id_vars=x, value_vars=ys, var_name="지표", value_name="값")
                fig = px.bar(long_df, x=x, y="값", color="지표", barmode="group",
                             facet_col="지표", facet_col_wrap=2, title="수치형 변수별 다중 패널 막대그래프")
        elif chart_type == "산점도 매트릭스":
            chosen = st.multiselect("변수 선택(최대 6개 권장)", nums,
                                    default=nums[:min(4, len(nums))])
            if len(chosen) >= 2:
                fig = px.scatter_matrix(df, dimensions=chosen, title="산점도 매트릭스")
            else:
                st.info("최소 2개의 수치형 변수를 선택하세요.")

        if fig is not None:
            fig.update_layout(height=650)
            show_plot(fig, "exploration_chart", "exploration_chart.png")

        st.divider()
        st.subheader("상관관계 히트맵")
        corr_cols = nums
        if len(corr_cols) >= 2:
            corr = df[corr_cols].corr(numeric_only=True)
            fig_corr = px.imshow(corr, text_auto=".2f", aspect="auto",
                                 color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                 title="수치형 변수 상관관계")
            show_plot(fig_corr, "correlation_heatmap", "correlation_heatmap.png")
        else:
            st.info("상관관계 히트맵을 만들 수 있는 수치형 변수가 부족합니다.")

        st.subheader("결측치 히트맵")
        if df.isna().sum().sum() > 0:
            # 열이 너무 많으면 결측치가 있는 변수 중심으로 표시
            miss_cols = df.columns[df.isna().any()].tolist()
            miss_view = df[miss_cols].isna().astype(int)
            fig_miss = px.imshow(miss_view.iloc[:500], aspect="auto",
                                 color_continuous_scale=["#F4F7FB", "#D9485F"],
                                 title="결측치 위치(1=결측, 최대 500행 표시)")
            show_plot(fig_miss, "missing_heatmap", "missing_heatmap.png")
        else:
            st.success("현재 데이터에는 결측치가 없습니다.")


# -------------------------------------------------------------------
# PAGE 3. 데이터 전처리
# -------------------------------------------------------------------
elif page == "데이터 전처리":
    st.title("🧹 데이터 전처리")
    df = get_df()
    if df is None:
        st.warning("먼저 데이터를 업로드하세요.")
    else:
        st.write(f"현재 데이터 크기: **{len(df):,}행 × {len(df.columns):,}열**")
        st.subheader("1. 결측치 처리")
        missing = df.isna().sum()
        st.dataframe(missing[missing > 0].rename("결측치 수").to_frame(), use_container_width=True)
        if missing.sum() == 0:
            st.success("결측치가 없습니다.")
        method = st.selectbox("결측치 처리 방법",
            ["평균값 대체(수치형)", "중앙값 대체(수치형)", "최빈값 대체(범주형)", "결측 행 삭제"])
        if st.button("결측치 처리 실행", type="primary", key="impute_btn"):
            new = df.copy()
            if method == "결측 행 삭제":
                new = new.dropna().reset_index(drop=True)
            elif method == "평균값 대체(수치형)":
                cols = numeric_cols(new)
                for col in cols:
                    if new[col].isna().any():
                        new[col] = new[col].fillna(new[col].mean())
            elif method == "중앙값 대체(수치형)":
                cols = numeric_cols(new)
                for col in cols:
                    if new[col].isna().any():
                        new[col] = new[col].fillna(new[col].median())
            else:
                cols = categorical_cols(new)
                for col in cols:
                    if new[col].isna().any() and not new[col].mode(dropna=True).empty:
                        new[col] = new[col].fillna(new[col].mode(dropna=True).iloc[0])
            st.session_state.df = new
            st.session_state.processed = True
            reset_model_state()
            st.success("결측치 처리가 완료되었습니다.")
            st.rerun()

        st.divider()
        st.subheader("2. 이상치 처리")
        numeric = numeric_cols(df)
        if not numeric:
            st.info("이상치 처리를 위한 수치형 변수가 없습니다.")
        else:
            outlier_method = st.radio("이상치 기준", ["IQR 기준", "Percentile 기준"], horizontal=True)
            treatment = st.radio("처리 방법", ["Clipping(경계값 대체)", "Row Removal(행 삭제)"], horizontal=True)
            selected_outliers = st.multiselect("처리할 변수(기본값: 모든 수치형 변수)", numeric, default=numeric)
            if outlier_method == "Percentile 기준":
                lower_p = st.slider("하위 백분위(%)", 0, 20, 1)
                upper_p = st.slider("상위 백분위(%)", 80, 100, 99)
            else:
                multiplier = st.slider("IQR 배수", 1.0, 3.0, 1.5, 0.1)
            if st.button("이상치 처리 실행", type="primary", key="outlier_btn"):
                new = df.copy()
                if selected_outliers:
                    keep = pd.Series(True, index=new.index)
                    for col in selected_outliers:
                        s = pd.to_numeric(new[col], errors="coerce")
                        if outlier_method == "IQR 기준":
                            q1, q3 = s.quantile(.25), s.quantile(.75)
                            iqr = q3 - q1
                            low, high = q1 - multiplier * iqr, q3 + multiplier * iqr
                        else:
                            low, high = s.quantile(lower_p / 100), s.quantile(upper_p / 100)
                        if treatment.startswith("Clipping"):
                            new[col] = s.clip(lower=low, upper=high)
                        else:
                            keep &= s.between(low, high) | s.isna()
                    if treatment.startswith("Row"):
                        new = new.loc[keep].reset_index(drop=True)
                st.session_state.df = new
                st.session_state.outlier_done = True
                reset_model_state()
                st.success("이상치 처리가 완료되었습니다.")
                st.rerun()

        st.divider()
        st.subheader("3. 문자열 → 수치형 변환(선택)")
        non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
        if non_numeric:
            convert_col = st.selectbox("변환할 변수", non_numeric, key="convert_col")
            before = df[[convert_col]].head(10).copy()
            after = pd.to_numeric(df[convert_col], errors="coerce").head(10).rename(convert_col)
            c1, c2 = st.columns(2)
            with c1:
                st.caption("변환 전 미리보기")
                st.dataframe(before, use_container_width=True)
            with c2:
                st.caption("변환 후 미리보기")
                st.dataframe(after.to_frame(), use_container_width=True)
            if st.button("수치형 변환 실행", key="convert_btn"):
                new = df.copy()
                new[convert_col] = pd.to_numeric(new[convert_col], errors="coerce")
                st.session_state.df = new
                reset_model_state()
                st.success(f"{convert_col} 변환 완료(변환 불가 값은 결측치가 됩니다).")
                st.rerun()
        else:
            st.info("문자열 변수가 없습니다.")

        st.divider()
        st.subheader("4. 범주형 변수 인코딩(선택)")
        cats = categorical_cols(df)
        if cats:
            enc_info = pd.DataFrame({
                "No.": range(1, len(cats) + 1),
                "변수명": cats,
                "고유값 수": [df[c].nunique(dropna=True) for c in cats],
                "샘플값": [", ".join(df[c].dropna().astype(str).unique()[:4]) for c in cats],
            })
            st.dataframe(enc_info, use_container_width=True, hide_index=True)
            encoding = st.radio("인코딩 방법", ["One-Hot Encoding", "Label Encoding"], horizontal=True)
            selected_enc = st.multiselect("인코딩할 변수(기본값: 모든 범주형 변수)", cats, default=cats)
            if st.button("인코딩 실행", key="encoding_btn"):
                new = df.copy()
                if selected_enc:
                    if encoding == "One-Hot Encoding":
                        new = pd.get_dummies(new, columns=selected_enc, dummy_na=True, dtype=int)
                    else:
                        for col in selected_enc:
                            new[col] = new[col].astype("category").cat.codes.replace(-1, np.nan)
                st.session_state.df = new
                reset_model_state()
                st.success("인코딩이 완료되었습니다.")
                st.rerun()
        else:
            st.info("인코딩할 범주형 변수가 없습니다.")


# -------------------------------------------------------------------
# PAGE 4. Feature Selection 및 데이터 분할
# -------------------------------------------------------------------
elif page == "데이터 분할":
    st.title("🧩 Feature Selection 및 데이터 분할")
    df = get_df()
    if df is None:
        st.warning("먼저 데이터를 업로드하세요.")
    else:
        st.subheader("1. Feature Selection")
        possible_targets = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        default_target = TARGET_DEFAULT if TARGET_DEFAULT in possible_targets else possible_targets[0]
        target_index = possible_targets.index(st.session_state.selected_target) if st.session_state.selected_target in possible_targets else possible_targets.index(default_target)
        target = st.selectbox("종속변수 Y(목표변수)", possible_targets, index=target_index)
        # 연봉 예측에서 직접적인 목표 누출 변수 및 ID는 기본 독립변수에서 제외
        default_features = [c for c in df.columns if c != target and c not in ID_COLUMNS + LEAKAGE_COLUMNS]
        if st.session_state.selected_features is not None:
            defaults = [c for c in st.session_state.selected_features if c in default_features]
        else:
            defaults = default_features
        features = st.multiselect("독립변수 X(여러 개 선택 가능)", default_features, default=defaults)
        if target in features:
            st.error("종속변수는 독립변수에 포함할 수 없습니다.")
        st.caption("기본 제외: job_id(식별자), salary_min_usd/salary_max_usd/salary_tier(목표 연봉 정보 누출 가능성이 높은 변수).")
        if st.button("Feature Selection 저장", type="primary"):
            if not features:
                st.error("독립변수를 1개 이상 선택하세요.")
            else:
                st.session_state.selected_target = target
                st.session_state.selected_features = features
                reset_model_state()
                st.success(f"저장 완료 · Y={target}, X={len(features)}개")
        st.divider()
        st.subheader("2. 데이터 분할")
        ratio = st.radio("학습 데이터 : 검증 데이터", ["7:3", "8:2"],
                         index=0 if st.session_state.split_ratio == "7:3" else 1,
                         horizontal=True)
        if st.button("데이터 분할 실행", type="primary"):
            if not st.session_state.selected_features:
                st.error("먼저 Feature Selection을 저장하세요.")
            elif st.session_state.selected_target not in df.columns:
                st.error("목표변수를 확인하세요.")
            else:
                ycol = st.session_state.selected_target
                X = df[st.session_state.selected_features].copy()
                y = pd.to_numeric(df[ycol], errors="coerce")
                valid = y.notna()
                X, y = X.loc[valid], y.loc[valid]
                if len(X) < 10:
                    st.error("모델 학습을 위해 유효한 데이터가 너무 적습니다.")
                else:
                    test_size = .3 if ratio == "7:3" else .2
                    Xtr, Xv, ytr, yv = train_test_split(
                        X, y, test_size=test_size, random_state=42
                    )
                    st.session_state.X_train = Xtr
                    st.session_state.X_valid = Xv
                    st.session_state.y_train = ytr
                    st.session_state.y_valid = yv
                    st.session_state.split_done = True
                    st.session_state.split_ratio = ratio
                    st.session_state.model_results = {}
                    st.session_state.model_predictions = {}
                    st.success("데이터 분할 완료!")
        if st.session_state.split_done:
            c = st.columns(3)
            c[0].metric("학습 데이터", f"{len(st.session_state.X_train):,}행")
            c[1].metric("검증 데이터", f"{len(st.session_state.X_valid):,}행")
            c[2].metric("분할 비율", st.session_state.split_ratio)
            st.info("현재 검증 데이터는 별도의 hold-out 검증 세트입니다. 최종 일반화 성능을 엄밀히 평가하려면 별도 테스트 세트를 추가하는 것이 좋습니다.")


# -------------------------------------------------------------------
# PAGE 5. 모델 학습
# -------------------------------------------------------------------
elif page == "모델 학습":
    st.title("🤖 모델 학습")
    if not st.session_state.split_done:
        st.warning("모델 학습 전, 데이터 분할 페이지에서 Feature Selection 저장과 데이터 분할을 완료하세요.")
    else:
        st.write(f"목표변수: **{st.session_state.selected_target}** · "
                 f"학습 {len(st.session_state.X_train):,}행 / 검증 {len(st.session_state.X_valid):,}행")
        model_choice = st.radio("학습할 모델 선택",
            ["선형 회귀(Linear Regression)", "의사결정 나무(Decision Tree)", "인공신경망(ANN · MLP)"],
            horizontal=False)
        Xtr_raw = st.session_state.X_train
        Xv_raw = st.session_state.X_valid
        ytr, yv = st.session_state.y_train, st.session_state.y_valid

        if model_choice.startswith("선형"):
            st.info("연봉(연속형 수치) 예측에는 Logistic Regression(로지스틱 회귀분석)이 적합하지 않습니다. "
                    "동일한 선형 계열의 회귀 문제용 Linear Regression(선형 회귀분석)을 사용합니다.")
            c1, c2 = st.columns(2)
            with c1:
                fit_intercept = st.checkbox("절편 포함", value=True)
            with c2:
                positive = st.checkbox("계수 양수 제한", value=False)
            model = LinearRegression(fit_intercept=fit_intercept, positive=positive)
            model_key = "Linear Regression"
        elif model_choice.startswith("의사결정"):
            c1, c2, c3 = st.columns(3)
            with c1:
                max_depth = st.slider("Max Depth(최대 깊이)", 1, 40, 8)
            with c2:
                min_split = st.slider("Min Samples Split(분할 최소 표본 수)", 2, 30, 2)
            with c3:
                criterion = st.selectbox("Criterion(분할 기준)", ["squared_error", "friedman_mse", "absolute_error", "poisson"])
            model = DecisionTreeRegressor(max_depth=max_depth, min_samples_split=min_split,
                                          criterion=criterion, random_state=42)
            model_key = "Decision Tree"
        else:
            c1, c2 = st.columns(2)
            with c1:
                hidden_label = st.selectbox("Hidden layers(은닉층 구조)",
                    ["(100,)", "(100, 50)", "(64, 32)", "(128, 64, 32)", "(50, 50)"], index=1)
                hidden = tuple(int(v.strip()) for v in hidden_label.strip("()").split(",") if v.strip())
                alpha = st.slider("Alpha(정규화 강도)", 0.00001, 0.1, 0.0001, format="%.5f")
                lr = st.select_slider("Learning Rate Init(초기 학습률)",
                    options=[0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05], value=0.001)
            with c2:
                max_iter = st.slider("Max Iter(최대 반복 횟수)", 100, 2000, 500, 100)
                activation = st.selectbox("Activation(활성화 함수)", ["relu", "tanh", "logistic", "identity"], index=0)
                batch = st.selectbox("Batch Size(배치 크기)", ["auto", 16, 32, 64, 128], index=2)
            batch_value = "auto" if batch == "auto" else int(batch)
            model = MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha,
                learning_rate_init=lr, max_iter=max_iter, activation=activation,
                batch_size=batch_value, early_stopping=True, random_state=42)
            model_key = "ANN (MLP)"

        if st.button("모델 학습", type="primary"):
            try:
                Xtr = prepare_model_data(Xtr_raw)
                Xv = prepare_model_data(Xv_raw)
                # 훈련/검증 열 정렬 일치
                Xv = Xv.reindex(columns=Xtr.columns, fill_value=0)
                pipe = make_model_pipeline(model, Xtr)
                with st.spinner("모델을 학습하고 검증 성능을 계산하고 있습니다..."):
                    pipe.fit(Xtr, ytr)
                    pred = pipe.predict(Xv)
                    metrics = metric_values(yv, pred)
                st.session_state.model_results[model_key] = metrics
                st.session_state.model_predictions[model_key] = {
                    "actual": np.asarray(yv), "predicted": np.asarray(pred),
                    "model": pipe, "parameters": str(model.get_params()),
                }
                st.success(f"{model_key} 학습 완료!")
                show_metrics(metrics)
                fig = px.scatter(x=yv, y=pred, labels={"x": "실제 연봉(USD)", "y": "예측 연봉(USD)"},
                                 title=f"{model_key}: 실제값 vs 예측값")
                minv, maxv = float(min(np.min(yv), np.min(pred))), float(max(np.max(yv), np.max(pred)))
                fig.add_trace(go.Scatter(x=[minv, maxv], y=[minv, maxv],
                                         mode="lines", name="완벽 예측선"))
                show_plot(fig, "prediction_scatter", "prediction_scatter.png")
                st.caption("ME = 실제값 − 예측값의 평균. MPE/MAPE는 실제값이 0인 관측치를 제외하고 계산합니다.")
            except Exception as e:
                st.error(f"모델 학습 중 오류가 발생했습니다: {e}")

        if st.session_state.model_results:
            st.divider()
            st.subheader("현재까지 학습된 모델")
            result_df = pd.DataFrame(st.session_state.model_results).T
            st.dataframe(result_df.style.format("{:,.3f}"), use_container_width=True)


# -------------------------------------------------------------------
# PAGE 6. 결과 분석
# -------------------------------------------------------------------
elif page == "결과 분석":
    st.title("📊 모델 성능 비교 및 결과 분석")
    results = st.session_state.model_results
    if not results:
        st.info("아직 학습된 모델이 없습니다. 모델 학습 페이지에서 모델을 먼저 학습하세요.")
    else:
        result_df = pd.DataFrame(results).T
        st.subheader("모델 간 성능 지표 비교표")
        st.caption("RMSE/MAE/MAPE는 낮을수록 일반적으로 좋습니다. ME는 0에 가까울수록 편향이 작습니다.")
        st.dataframe(result_df.style.format("{:,.3f}"), use_container_width=True)
        st.download_button("📥 성능 비교표 CSV 다운로드",
            result_df.to_csv(index=True, index_label="모델", encoding="utf-8-sig").encode("utf-8-sig"),
            file_name="model_performance_comparison.csv", mime="text/csv")
        metric_to_plot = st.selectbox("비교할 성능 지표", result_df.columns.tolist(), index=result_df.columns.tolist().index("RMSE"))
        chart_df = result_df.reset_index(names="모델")
        fig = px.bar(chart_df, x="모델", y=metric_to_plot, color="모델",
                     title=f"모델별 {metric_to_plot} 비교", text_auto=".3f")
        show_plot(fig, "model_comparison", "model_comparison.png")

        st.subheader("모델별 상세 예측 결과")
        chosen_model = st.selectbox("확인할 모델", list(st.session_state.model_predictions.keys()))
        detail = st.session_state.model_predictions[chosen_model]
        pred_df = pd.DataFrame({"실제 연봉(USD)": detail["actual"],
                                "예측 연봉(USD)": detail["predicted"]})
        pred_df["오차(실제-예측)"] = pred_df["실제 연봉(USD)"] - pred_df["예측 연봉(USD)"]
        st.dataframe(pred_df.head(100), use_container_width=True)
        st.download_button("예측 결과 CSV 다운로드",
            pred_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
            file_name=f"{chosen_model.replace(' ', '_')}_predictions.csv", mime="text/csv")
