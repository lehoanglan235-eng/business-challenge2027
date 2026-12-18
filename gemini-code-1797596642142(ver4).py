import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

# ---------------------------------------------------------
# 0. 페이지 기본 설정 및 디자인(사이드바 연보라색, 연한 3D 별하늘 배경)
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI 직무 연봉 예측 서비스",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

def apply_custom_theme():
    st.markdown(
        """
        <style>
        /* 사이드바: 연한 보라색 */
        [data-testid="stSidebar"] {
            background-color: #F3E8FF !important;
            border-right: 1px solid #E2D1F9;
        }

        /* 메인 페이지 배경: 내용이 가리지 않도록 연한 3D 별하늘 효과 */
        .stApp {
            background-color: #F6F7FC;
            background-image:
                radial-gradient(ellipse at 20% 20%, rgba(167, 139, 250, 0.14) 0%, transparent 50%),
                radial-gradient(ellipse at 80% 75%, rgba(96, 165, 250, 0.14) 0%, transparent 55%),
                radial-gradient(2px 2px at 40px 60px, rgba(99, 102, 241, 0.45), transparent),
                radial-gradient(1.5px 1.5px at 130px 180px, rgba(139, 92, 246, 0.40), transparent),
                radial-gradient(2.5px 2.5px at 260px 90px, rgba(59, 130, 246, 0.35), transparent),
                radial-gradient(1px 1px at 340px 240px, rgba(79, 70, 229, 0.45), transparent),
                radial-gradient(2px 2px at 460px 140px, rgba(168, 85, 247, 0.35), transparent);
            background-size: 100% 100%, 100% 100%, 500px 320px, 420px 280px, 560px 360px, 380px 300px, 480px 340px;
            background-attachment: fixed;
        }

        /* 본문 가독성을 위한 은은한 반투명 레이어 */
        .main .block-container {
            background-color: rgba(255, 255, 255, 0.84);
            backdrop-filter: blur(4px);
            border-radius: 16px;
            padding: 2rem 2.5rem;
            margin-top: 1rem;
            box-shadow: 0 4px 20px rgba(109, 40, 217, 0.05);
        }
        </style>
        """,
        unsafe_allow_html=True
    )

apply_custom_theme()

# 페이지 이동 시에도 데이터가 유지되도록 세션 상태 초기화
def init_session_state():
    defaults = {
        "raw_df": None,              # 원본 데이터프레임
        "df": None,                  # 전처리 진행 중인 데이터프레임
        "file_name": None,           # 업로드된 파일명
        "missing_done": False,       # 1. 결측치 처리 실행 여부
        "outlier_done": False,       # 2. 이상치 처리 실행 여부
        "encoding_done": False,      # 3. 인코딩 실행 여부
        "feature_saved": False,      # Feature Selection 저장 여부
        "split_done": False,         # 데이터 분할 실행 여부
        "target_col": "annual_salary_usd", # 기본 종속변수
        "feature_cols": [],          # 선택된 독립변수 리스트
        "X_train": None,
        "X_test": None,
        "y_train": None,
        "y_test": None,
        "model_results": {},         # 검증 데이터 기준 평가지표 (비교표용)
        "model_train_results": {},   # 학습 데이터 기준 평가지표 (과학습 확인용)
        "model_predictions": {},     # 모델별 상세 예측 결과 (실제/예측/오차)
        "trained_models": {},        # 학습된 실제 모델 객체 저장
        "trained_scalers": {}        # 모델별 스케일러 저장 (스케일링 적용 모델용)
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

init_session_state()

# ---------------------------------------------------------
# 유틸리티 함수 정의
# ---------------------------------------------------------
def calculate_regression_metrics(y_true, y_pred):
    """5가지 회귀 성능 지표(ME, RMSE, MAE, MPE, MAPE) 계산"""
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    
    # ME (Mean Error)
    me = np.mean(y_true - y_pred)
    # RMSE (Root Mean Squared Error)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    # MAE (Mean Absolute Error)
    mae = mean_absolute_error(y_true, y_pred)
    
    # MPE & MAPE (0으로 나누는 오류 방지를 위해 0이 아닌 값만 필터링)
    non_zero_mask = y_true != 0
    if np.any(non_zero_mask):
        mpe = np.mean((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask]) * 100
        mape = np.mean(np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask])) * 100
    else:
        mpe, mape = np.nan, np.nan
        
    return {
        "ME": round(me, 2),
        "RMSE": round(rmse, 2),
        "MAE": round(mae, 2),
        "MPE (%)": round(mpe, 2),
        "MAPE (%)": round(mape, 2)
    }

def reset_downstream_states():
    """데이터가 변경되었을 때 이후 단계(분할, 모델 학습) 상태 초기화"""
    st.session_state.feature_saved = False
    st.session_state.split_done = False
    st.session_state.X_train = None
    st.session_state.X_test = None
    st.session_state.y_train = None
    st.session_state.y_test = None
    st.session_state.model_results = {}
    st.session_state.model_train_results = {}
    st.session_state.model_predictions = {}
    st.session_state.trained_models = {}
    st.session_state.trained_scalers = {}

# ---------------------------------------------------------
# 사이드바 구성 (메뉴 네비게이션 및 실시간 상태 모니터링)
# ---------------------------------------------------------
st.sidebar.title("💼 AI 직무 연봉 예측 시스템")
st.sidebar.markdown("---")

menu = st.sidebar.radio(
    "📌 메뉴 이동",
    [
        "1. 메인 메뉴 (데이터 업로드)",
        "2. 데이터 탐색 (EDA)",
        "3. 데이터 전처리",
        "4. 데이터 분할",
        "5. 모델 학습",
        "6. 결과 분석",
        "7. 연봉 예측 시뮬레이션"
    ]
)

st.sidebar.markdown("---")
st.sidebar.subheader("📊 현재 파이프라인 상태")

if st.session_state.df is not None:
    df_curr = st.session_state.df
    st.sidebar.info(f"📁 파일: {st.session_state.file_name}")
    
    st.sidebar.markdown("**[데이터 전처리 상태]**")
    # 1. 결측치 처리 상태
    total_missing = int(df_curr.isnull().sum().sum())
    if st.session_state.missing_done:
        st.sidebar.success("✅ 결측치 처리 완료")
    else:
        st.sidebar.warning(f"⚠️ 결측치 처리 미실행 (잔여 {total_missing}개)")
        
    # 2. 이상치 처리 상태
    if st.session_state.outlier_done:
        st.sidebar.success("✅ 이상치 처리 완료")
    else:
        st.sidebar.warning("⚠️ 이상치 처리 미실행")

    # 3. 인코딩 상태
    if st.session_state.encoding_done:
        st.sidebar.success("✅ 인코딩 완료")
    else:
        st.sidebar.warning("⚠️ 인코딩 미실행")
        
    st.sidebar.markdown("**[데이터 분할 상태]**")
    # 1. Feature Selection 저장 상태
    if st.session_state.feature_saved:
        st.sidebar.success("✅ Feature Selection 저장 완료")
    else:
        st.sidebar.warning("⚠️ Feature Selection 미저장")

    # 2. 데이터 분할 실행 상태
    if st.session_state.split_done:
        st.sidebar.success("✅ 데이터 분할 완료")
    else:
        st.sidebar.warning("⚠️ 데이터 분할 미실행")
else:
    st.sidebar.error("❌ 데이터 미업로드")

# ---------------------------------------------------------
# 페이지 1: 메인 메뉴
# ---------------------------------------------------------
if menu == "1. 메인 메뉴 (데이터 업로드)":
    st.title("🏠 메인 메뉴: 데이터 업로드 및 요약")
    st.markdown("분석할 데이터 파일(`ai_jobs_market_2025_2026` CSV 또는 Excel)을 업로드하세요.")
    
    uploaded_file = st.file_uploader("데이터 파일 선택 (CSV, XLSX)", type=["csv", "xlsx", "xls"])
    
    if uploaded_file is not None:
        if st.session_state.file_name != uploaded_file.name:
            try:
                if uploaded_file.name.endswith('.csv'):
                    loaded_df = pd.read_csv(uploaded_file)
                else:
                    loaded_df = pd.read_excel(uploaded_file)
                
                st.session_state.raw_df = loaded_df.copy()
                st.session_state.df = loaded_df.copy()
                st.session_state.file_name = uploaded_file.name
                st.session_state.missing_done = False
                st.session_state.outlier_done = False
                st.session_state.encoding_done = False
                reset_downstream_states()
                st.rerun()
            except Exception as e:
                st.error(f"파일을 읽는 중 오류가 발생했습니다: {e}")
                
    if st.session_state.df is not None:
        df = st.session_state.df
        
        col_btn1, col_btn2 = st.columns([8, 2])
        with col_btn1:
            st.success(f"현재 로드된 데이터: **{st.session_state.file_name}**")
        with col_btn2:
            if st.button("🔄 원본 데이터로 초기화"):
                st.session_state.df = st.session_state.raw_df.copy()
                st.session_state.missing_done = False
                st.session_state.outlier_done = False
                st.session_state.encoding_done = False
                reset_downstream_states()
                st.rerun()
                
        st.subheader("1️⃣ 데이터 미리보기 (전체 데이터)")
        m1, m2 = st.columns(2)
        m1.metric("전체 행 수 (Rows)", f"{df.shape[0]:,} 행")
        m2.metric("전체 열 수 (Columns)", f"{df.shape[1]:,} 열")
        
        st.dataframe(df, use_container_width=True)
        
        st.subheader("2️⃣ 기술 통계량 (전체 변수)")
        st.dataframe(df.describe(include='all').T, use_container_width=True)
    else:
        st.info("👆 위에서 데이터 파일을 업로드하면 데이터 미리보기와 기술 통계량이 표시됩니다.")

# ---------------------------------------------------------
# 페이지 2: 데이터 탐색 (EDA)
# ---------------------------------------------------------
elif menu == "2. 데이터 탐색 (EDA)":
    st.title("🔍 데이터 탐색 (Exploratory Data Analysis)")
    
    if st.session_state.df is None:
        st.warning("⚠️ 먼저 '1. 메인 메뉴'에서 데이터 파일을 업로드해 주세요.")
        st.stop()
        
    df = st.session_state.df
    
    # 가변수/이진 변수(is_senior, is_remote_friendly, is_llm_role 등)는 시각화에서 범주형으로 간주
    explicit_cat_cols = ["is_senior", "is_remote_friendly", "is_llm_role"]
    cat_cols = []
    num_cols = []
    for c in df.columns:
        unique_non_null = set(df[c].dropna().unique())
        if (
            not pd.api.types.is_numeric_dtype(df[c])
            or c in explicit_cat_cols
            or (unique_non_null.issubset({0, 1}) and len(unique_non_null) > 0)
        ):
            cat_cols.append(c)
        else:
            num_cols.append(c)
    all_cols = df.columns.tolist()

    # 기능 1: 기초 정보
    st.subheader("1️⃣ 데이터 기초 정보")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("행 수", f"{df.shape[0]:,}")
    c2.metric("열 수", f"{df.shape[1]:,}")
    c3.metric("총 결측치 수", f"{df.isnull().sum().sum():,}")
    c4.metric("중복 행 수", f"{df.duplicated().sum():,}")
    
    st.markdown("---")
    
    # 기능 2: 변수 정보 표 및 원 그래프
    st.subheader("2️⃣ 변수 상세 정보 및 유형 비율")
    col_table, col_pie = st.columns([6, 4])
    
    var_info_list = []
    for idx, col in enumerate(df.columns, 1):
        dtype_str = str(df[col].dtype)
        var_type = "범주형 (문자열/이진)" if col in cat_cols else "연속형 (수치형)"
        missing_cnt = df[col].isnull().sum()
        missing_pct = round((missing_cnt / len(df)) * 100, 2)
        unique_cnt = df[col].nunique()
        
        var_info_list.append({
            "No": idx,
            "변수명": col,
            "데이터 타입": dtype_str,
            "변수 구분": var_type,
            "결측치 수": missing_cnt,
            "결측치 비율 (%)": missing_pct,
            "고유값 수": unique_cnt
        })
    var_info_df = pd.DataFrame(var_info_list)
    
    with col_table:
        st.dataframe(var_info_df, use_container_width=True, hide_index=True)
        
    with col_pie:
        type_counts = var_info_df["변수 구분"].value_counts().reset_index()
        type_counts.columns = ["변수 구분", "개수"]
        fig_pie = px.pie(
            type_counts, values="개수", names="변수 구분",
            title="변수 유형 비율 (범주형 vs 연속형)",
            hole=0.35, color_discrete_sequence=px.colors.qualitative.Set2
        )
        st.plotly_chart(fig_pie, use_container_width=True, config={"displaylogo": False})
        
    st.markdown("---")
    
    # 기능 3: 변수 시각화
    st.subheader("3️⃣ 변수 시각화")
    st.caption("💡 각 그래프 우측 상단 툴바의 📷(카메라) 아이콘으로 이미지 다운로드, 양방향 화살표 아이콘으로 전체 보기(Full Screen)가 가능합니다.")
    
    graph_types = [
        "히스토그램",
        "박스 플롯",
        "산점도",
        "막대그래프",
        "선그래프",
        "색상-코드화된 산점도",
        "다중 패널 막대그래프",
        "산점도 매트릭스"
    ]
    selected_graph = st.selectbox("1. 그래프 유형을 먼저 선택하세요:", graph_types)
    
    cat_examples = ", ".join(cat_cols[:5]) if cat_cols else "범주형 변수"
    recommendations = {
        "히스토그램": "👉 **추천 변수 조합**: X축 = **연속형(수치형)** 변수 (Y축은 빈도수로 자동 집계됩니다)",
        "박스 플롯": f"👉 **추천 변수 조합**: X축 = **범주형 변수** 추천 (예: `{cat_examples}`), Y축 = **연속형(수치형)** 변수 1개 선택",
        "산점도": "👉 **추천 변수 조합**: X축 = **연속형**, Y축 = **연속형** 변수 (예: 경력 연수 vs 연봉)",
        "막대그래프": f"👉 **추천 변수 조합**: X축 = **범주형** 변수 (예: `{cat_examples}`), Y축 = **연속형** 변수",
        "선그래프": "👉 **추천 변수 조합**: X축 = **시간/순서형(posting_year 등)** 변수, Y축 = **연속형** 변수",
        "색상-코드화된 산점도": f"👉 **추천 변수 조합**: X축 = **연속형**, Y축 = **연속형**, 색상(Color) = **범주형** 변수 (예: `{cat_examples}`)",
        "다중 패널 막대그래프": f"👉 **추천 변수 조합**: X축 = **범주형**, Y축 = **연속형**, 패널 구분(Facet) = **범주형** 변수 (예: `{cat_examples}`)",
        "산점도 매트릭스": "👉 **추천 변수 조합**: 상관관계를 한눈에 볼 **2~5개의 연속형(수치형)** 변수 선택"
    }
    st.info(recommendations[selected_graph])
    
    df_viz = df.copy()
    for c in cat_cols:
        df_viz[c] = df_viz[c].astype(str)
        
    fig = None
    
    if selected_graph == "히스토그램":
        x_col = st.selectbox("X축 변수 선택", all_cols, index=all_cols.index("annual_salary_usd") if "annual_salary_usd" in all_cols else 0)
        fig = px.histogram(df_viz, x=x_col, title=f"{x_col} 히스토그램", marginal="box")
        
    elif selected_graph == "박스 플롯":
        c1, c2 = st.columns(2)
        default_box_x = all_cols.index(cat_cols[0]) if cat_cols else 0
        default_box_y = all_cols.index("annual_salary_usd") if "annual_salary_usd" in all_cols else min(1, len(all_cols)-1)
        x_col = c1.selectbox("X축 변수 선택 (모든 변수 포함 - 범주형 추천)", all_cols, index=default_box_x)
        y_col = c2.selectbox("Y축 변수 선택 (1개 선택)",