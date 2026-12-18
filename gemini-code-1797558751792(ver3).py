import streamlit as st
import hmac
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
    
    import hmac

def check_password():
    """비밀번호가 일치할 때만 True를 반환하는 인증 함수"""
    def password_entered():
        if hmac.compare_digest(st.session_state["password_input"], st.secrets["app_password"]):
            st.session_state["password_correct"] = True
            del st.session_state["password_input"]  # 보안을 위해 입력값 즉시 삭제
        else:
            st.session_state["password_correct"] = False

    # 이미 인증된 경우 바로 통과
    if st.session_state.get("password_correct", False):
        return True

    # 비밀번호 입력 화면
    st.title("🔒 AI 직무 연봉 예측 시스템")
    st.info("접속 권한 확인을 위해 비밀번호를 입력해 주세요.")
    st.text_input(
        "비밀번호",
        type="password",
        on_change=password_entered,
        key="password_input"
    )
    if "password_correct" in st.session_state and not st.session_state["password_correct"]:
        st.error("😕 비밀번호가 올바르지 않습니다. 다시 입력해 주세요.")
    return False

# 비밀번호를 통과하지 못하면 아래 앱 코드 실행 중단
if not check_password():
    st.stop()
    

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
        "model_predictions": {}      # 모델별 상세 예측 결과 (실제/예측/오차)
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
        "6. 결과 분석"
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
    st.markdown(
        """
        <div style="
            background: linear-gradient(120deg, #6366F1 0%, #8B5CF6 55%, #14B8A6 100%);
            padding: 2.2rem 2.4rem;
            border-radius: 20px;
            color: #FFFFFF;
            margin-bottom: 1.5rem;
            box-shadow: 0 10px 28px rgba(99, 102, 241, 0.22);
        ">
            <h1 style="margin: 0 0 0.6rem 0; font-size: 2.1rem; font-weight: 800; color: #FFFFFF;">
                AI 직무 연봉 예측
            </h1>
            <p style="margin: 0 0 1.2rem 0; font-size: 1.02rem; line-height: 1.6; color: rgba(255,255,255,0.92);">
                AI 직무 채용 데이터를 업로드하고, 탐색·전처리·모델 학습·성능 비교까지 한 화면 흐름으로 수행할 수 있는 데이터 분석 앱입니다.
            </p>
            <div style="display: flex; flex-wrap: wrap; gap: 0.5rem;">
                <span style="background: rgba(255,255,255,0.20); padding: 0.35rem 0.85rem; border-radius: 999px; font-size: 0.82rem; font-weight: 600;">EDA</span>
                <span style="background: rgba(255,255,255,0.20); padding: 0.35rem 0.85rem; border-radius: 999px; font-size: 0.82rem; font-weight: 600;">Preprocessing</span>
                <span style="background: rgba(255,255,255,0.20); padding: 0.35rem 0.85rem; border-radius: 999px; font-size: 0.82rem; font-weight: 600;">Linear Regression</span>
                <span style="background: rgba(255,255,255,0.20); padding: 0.35rem 0.85rem; border-radius: 999px; font-size: 0.82rem; font-weight: 600;">Decision Tree</span>
                <span style="background: rgba(255,255,255,0.20); padding: 0.35rem 0.85rem; border-radius: 999px; font-size: 0.82rem; font-weight: 600;">DNN(MLP)</span>
                <span style="background: rgba(255,255,255,0.20); padding: 0.35rem 0.85rem; border-radius: 999px; font-size: 0.82rem; font-weight: 600;">RMSE / MAE / MAPE</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("#### 주요 기능")
    st.caption("전용 순서형 인코딩과 과적합(Train/Validation) 동시 검증을 지원하는 AI 직무 연봉 회귀 분석 대시보드입니다.")

    f_col1, f_col2, f_col3 = st.columns(3)
    card_style = """
        background: #FFFFFF;
        border: 1px solid #EDE9FE;
        border-radius: 16px;
        padding: 1.3rem 1.4rem;
        height: 100%;
        box-shadow: 0 4px 14px rgba(109, 40, 217, 0.05);
    """
    icon_box_style = """
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 44px;
        height: 44px;
        border-radius: 12px;
        background: #F5F3FF;
        font-size: 1.3rem;
        margin-bottom: 0.9rem;
    """

    with f_col1:
        st.markdown(
            f"""
            <div style="{card_style}">
                <div style="{icon_box_style}">📁</div>
                <div style="font-size: 1.05rem; font-weight: 700; color: #1E1B4B; margin-bottom: 0.4rem;">데이터 업로드</div>
                <div style="font-size: 0.88rem; color: #4B5563; line-height: 1.55;">
                    CSV/Excel 파일을 업로드하고 전체 데이터 미리보기와 기술 통계량을 즉시 확인합니다.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with f_col2:
        st.markdown(
            f"""
            <div style="{card_style}">
                <div style="{icon_box_style}">🧪</div>
                <div style="font-size: 1.05rem; font-weight: 700; color: #1E1B4B; margin-bottom: 0.4rem;">탐색 & 전처리</div>
                <div style="font-size: 0.88rem; color: #4B5563; line-height: 1.55;">
                    시각화·히트맵 확인, 결측치/이상치 처리, 전용 순서형 및 One-Hot/Label 인코딩을 지원합니다.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with f_col3:
        st.markdown(
            f"""
            <div style="{card_style}">
                <div style="{icon_box_style}">📈</div>
                <div style="font-size: 1.05rem; font-weight: 700; color: #1E1B4B; margin-bottom: 0.4rem;">모델 비교</div>
                <div style="font-size: 0.88rem; color: #4B5563; line-height: 1.55;">
                    Linear Regression, Decision Tree, DNN(MLP)을 학습하고 5대 회귀 지표로 비교합니다.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("<div style='margin-bottom: 1.2rem;'></div>", unsafe_allow_html=True)
    st.markdown("분석할 데이터 파일을 업로드하세요.")
    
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
        y_col = c2.selectbox("Y축 변수 선택 (1개 선택)", all_cols, index=default_box_y)
        fig = px.box(df_viz, x=x_col, y=y_col, color=x_col, title=f"{x_col}에 따른 {y_col} 박스 플롯")
            
    elif selected_graph == "산점도":
        c1, c2 = st.columns(2)
        x_col = c1.selectbox("X축 변수 선택", all_cols, index=0)
        y_col = c2.selectbox("Y축 변수 선택", all_cols, index=all_cols.index("annual_salary_usd") if "annual_salary_usd" in all_cols else min(1, len(all_cols)-1))
        fig = px.scatter(df_viz, x=x_col, y=y_col, title=f"{x_col} vs {y_col} 산점도", opacity=0.7)
        
    elif selected_graph == "막대그래프":
        c1, c2 = st.columns(2)
        x_col = c1.selectbox("X축 변수 선택", all_cols, index=all_cols.index(cat_cols[0]) if cat_cols else 0)
        y_col = c2.selectbox("Y축 변수 선택", all_cols, index=all_cols.index("annual_salary_usd") if "annual_salary_usd" in all_cols else 0)
        if pd.api.types.is_numeric_dtype(df[y_col]) and y_col not in cat_cols:
            agg_df = df_viz.groupby(x_col, as_index=False)[y_col].mean()
            fig = px.bar(agg_df, x=x_col, y=y_col, title=f"{x_col}별 평균 {y_col} 막대그래프", color=x_col)
        else:
            fig = px.bar(df_viz, x=x_col, y=y_col, title=f"{x_col} vs {y_col} 막대그래프")
            
    elif selected_graph == "선그래프":
        c1, c2 = st.columns(2)
        default_line_x = all_cols.index("posting_year") if "posting_year" in all_cols else 0
        x_col = c1.selectbox("X축 변수 선택", all_cols, index=default_line_x)
        y_col = c2.selectbox("Y축 변수 선택", all_cols, index=all_cols.index("annual_salary_usd") if "annual_salary_usd" in all_cols else 0)
        
        line_df = df_viz.copy()
        if x_col == "posting_year":
            line_df["posting_year_clean"] = pd.to_numeric(df["posting_year"], errors="coerce").dropna().astype(int).astype(str)
            line_df = line_df[line_df["posting_year_clean"].isin(["2025", "2026"])].copy()
            line_df[x_col] = line_df["posting_year_clean"]
            
        if pd.api.types.is_numeric_dtype(df[y_col]) and y_col not in cat_cols:
            agg_df = line_df.groupby(x_col, as_index=False)[y_col].mean().sort_values(by=x_col)
            fig = px.line(agg_df, x=x_col, y=y_col, markers=True, title=f"{x_col}에 따른 {y_col} 추이 (평균)")
        else:
            fig = px.line(line_df.sort_values(by=x_col), x=x_col, y=y_col, markers=True, title=f"{x_col} vs {y_col} 선그래프")
            
        if x_col == "posting_year":
            fig.update_xaxes(type="category", categoryorder="array", categoryarray=["2025", "2026"])
            
    elif selected_graph == "색상-코드화된 산점도":
        c1, c2, c3 = st.columns(3)
        x_col = c1.selectbox("X축 변수 선택", all_cols, index=0)
        y_col = c2.selectbox("Y축 변수 선택", all_cols, index=all_cols.index("annual_salary_usd") if "annual_salary_usd" in all_cols else min(1, len(all_cols)-1))
        color_col = c3.selectbox("색상 구분(Color) 변수 선택", all_cols, index=all_cols.index(cat_cols[0]) if cat_cols else 0)
        fig = px.scatter(df_viz, x=x_col, y=y_col, color=color_col, title=f"{x_col} vs {y_col} (색상: {color_col})", opacity=0.75)
        
    elif selected_graph == "다중 패널 막대그래프":
        c1, c2, c3 = st.columns(3)
        x_col = c1.selectbox("X축 변수 선택", all_cols, index=all_cols.index(cat_cols[0]) if cat_cols else 0)
        y_col = c2.selectbox("Y축 변수 선택", all_cols, index=all_cols.index("annual_salary_usd") if "annual_salary_usd" in all_cols else 0)
        facet_col = c3.selectbox("패널 분리(Facet) 기준 변수", all_cols, index=all_cols.index(cat_cols[1]) if len(cat_cols) > 1 else 0)
        if pd.api.types.is_numeric_dtype(df[y_col]) and y_col not in cat_cols:
            agg_df = df_viz.groupby([x_col, facet_col], as_index=False)[y_col].mean()
            fig = px.bar(agg_df, x=x_col, y=y_col, color=x_col, facet_col=facet_col, title=f"{facet_col}별 {x_col}의 평균 {y_col}")
        else:
            fig = px.bar(df_viz, x=x_col, y=y_col, facet_col=facet_col, title=f"{facet_col}별 {x_col} vs {y_col}")
            
    elif selected_graph == "산점도 매트릭스":
        default_mat = num_cols[:4] if len(num_cols) >= 4 else num_cols
        mat_cols = st.multiselect("산점도 매트릭스에 포함할 변수 선택 (2개 이상)", all_cols, default=default_mat)
        if len(mat_cols) >= 2:
            fig = px.scatter_matrix(df_viz, dimensions=mat_cols, title="선택 변수 산점도 매트릭스")
            fig.update_traces(diagonal_visible=False)
            
    if fig is not None:
        st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})
        
    st.markdown("---")
    
    # 상관관계 히트맵 및 결측치 히트맵
    st.subheader("4️⃣ 상관관계 히트맵 & 결측치 히트맵")
    tab_corr, tab_miss = st.tabs(["🔥 상관관계 히트맵", "🧩 결측치 히트맵"])
    
    with tab_corr:
        # 이진 변수(0/1)와 연속형 변수 간 상관관계도 함께 확인
        numeric_all = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_all) >= 2:
            corr_matrix = df[numeric_all].corr()
            fig_corr = px.imshow(
                corr_matrix,
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale="RdBu_r",
                zmin=-1, zmax=1,
                title="수치형 변수 간 상관관계 히트맵"
            )
            st.plotly_chart(fig_corr, use_container_width=True, config={"displaylogo": False})
        else:
            st.info("상관관계 히트맵을 그리기 위한 수치형 변수가 2개 미만입니다.")
            
    with tab_miss:
        missing_matrix = df.isnull().astype(int)
        fig_miss = px.imshow(
            missing_matrix,
            aspect="auto",
            zmin=0,  # 최소값 0 고정 (하늘색)
            zmax=1,  # 최대값 1 고정 (빨간색)
            color_continuous_scale=[[0, "#E8F4F8"], [1, "#E74C3C"]],
            title="데이터 결측치 분포 히트맵 (빨간색: 결측치, 하늘색: 정상 데이터)"
        )
        fig_miss.update_coloraxes(showscale=False)
        st.plotly_chart(fig_miss, use_container_width=True, config={"displaylogo": False})

# ---------------------------------------------------------
# 페이지 3: 데이터 전처리
# ---------------------------------------------------------
elif menu == "3. 데이터 전처리":
    st.title("🛠️ 데이터 전처리")
    
    if st.session_state.df is None:
        st.warning("⚠️ 먼저 '1. 메인 메뉴'에서 데이터 파일을 업로드해 주세요.")
        st.stop()
        
    df = st.session_state.df.copy()
    
    # 기능 1: 결측치 처리
    st.subheader("1️⃣ 결측치 처리")
    missing_series = df.isnull().sum()
    missing_cols = missing_series[missing_series > 0]
    
    if len(missing_cols) == 0:
        st.success("🎉 현재 데이터에 결측치가 존재하지 않습니다! (결측치 0개)")
    else:
        st.warning(f"현재 총 **{missing_cols.sum()}개**의 결측치가 다음 변수에 존재합니다:")
        st.dataframe(missing_cols.rename("결측치 개수").to_frame().T, use_container_width=True)
        
    missing_method = st.selectbox(
        "결측치 처리 방법 선택",
        [
            "평균값 대체 (수치형)",
            "중앙값 대체 (수치형)",
            "최빈값 대체 (범주형)",
            "행 삭제 (결측치 포함 행 제거)"
        ]
    )
    
    if st.button("결측치 처리 실행", type="primary"):
        if missing_method == "평균값 대체 (수치형)":
            num_c = df.select_dtypes(include=[np.number]).columns
            df[num_c] = df[num_c].fillna(df[num_c].mean())
        elif missing_method == "중앙값 대체 (수치형)":
            num_c = df.select_dtypes(include=[np.number]).columns
            df[num_c] = df[num_c].fillna(df[num_c].median())
        elif missing_method == "최빈값 대체 (범주형)":
            cat_c = df.select_dtypes(exclude=[np.number]).columns
            for c in cat_c:
                if not df[c].mode().empty:
                    df[c] = df[c].fillna(df[c].mode()[0])
        elif missing_method == "행 삭제 (결측치 포함 행 제거)":
            df = df.dropna().reset_index(drop=True)
            
        st.session_state.df = df
        st.session_state.missing_done = True
        reset_downstream_states()
        st.rerun()
        
    st.markdown("---")
    
    # 기능 2: 이상치 처리
    st.subheader("2️⃣ 이상치 처리")
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if not num_cols:
        st.info("이상치를 처리할 수치형 변수가 없습니다.")
    else:
        col_out1, col_out2 = st.columns(2)
        outlier_criterion = col_out1.selectbox("이상치 설정 기준", ["IQR 기준 (1.5 * IQR)", "Percentile 기준 (상·하위 1%)"])
        outlier_action = col_out2.selectbox("이상치 처리 방법", ["Clipping (경계값으로 대체)", "Row Removal (이상치 행 삭제)"])
        
        target_outlier_cols = st.multiselect(
            "처리할 변수 선택 (기본값: 모든 수치형 변수, 필요 없는 변수는 X를 눌러 제거)",
            options=num_cols,
            default=num_cols
        )
        
        if st.button("이상치 처리 실행", type="primary"):
            if target_outlier_cols:
                if outlier_action == "Clipping (경계값으로 대체)":
                    for col in target_outlier_cols:
                        if outlier_criterion.startswith("IQR"):
                            Q1 = df[col].quantile(0.25)
                            Q3 = df[col].quantile(0.75)
                            IQR = Q3 - Q1
                            lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
                        else:
                            lower, upper = df[col].quantile(0.01), df[col].quantile(0.99)
                        df[col] = df[col].clip(lower=lower, upper=upper)
                else:
                    mask = pd.Series(True, index=df.index)
                    for col in target_outlier_cols:
                        if outlier_criterion.startswith("IQR"):
                            Q1 = df[col].quantile(0.25)
                            Q3 = df[col].quantile(0.75)
                            IQR = Q3 - Q1
                            lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
                        else:
                            lower, upper = df[col].quantile(0.01), df[col].quantile(0.99)
                        mask &= (df[col] >= lower) & (df[col] <= upper)
                    df = df[mask].reset_index(drop=True)
                    
                st.session_state.df = df
                st.session_state.outlier_done = True
                reset_downstream_states()
                st.rerun()
            else:
                st.warning("이상치를 처리할 변수를 최소 1개 이상 선택해주세요.")
                
    st.markdown("---")
    
    # 기능 3: 범주형 변수 인코딩 (선택 기능)
    st.subheader("3️⃣ 범주형 변수 인코딩 [선택 사항]")
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    
    # 전용 순서형 인코딩(Ordinal Mapping) 정의
    ORDINAL_MAPS = {
        "experience_level": {
            "Entry (0-2 yrs)": 0,
            "Mid (3-5 yrs)": 1,
            "Senior (6-9 yrs)": 2,
            "Lead (10+ yrs)": 3,
        },
        "education_required": {
            "Bootcamp/Self-taught": 0,
            "Associate's": 1,
            "Bachelor's": 2,
            "Master's": 3,
            "PhD": 4,
        },
        "company_size": {
            "Startup (1-50)": 0,
            "SME (51-500)": 1,
            "Mid-size (501-5000)": 2,
            "Enterprise (5000+)": 3,
            "Big Tech (FAANG+)": 4,
        },
        "salary_tier": {
            "Entry (<$100k)": 0,
            "Mid ($100-150k)": 1,
            "Upper-Mid ($150-200k)": 2,
            "Senior ($200-300k)": 3,
            "Elite (>$300k)": 4,
        },
    }

    def apply_ordinal_mapping(series, mapping):
        cleaned = series.astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
        norm_map = {" ".join(k.split()): v for k, v in mapping.items()}
        return cleaned.map(norm_map)

    if not cat_cols:
        st.info("인코딩이 필요한 범주형 변수가 없습니다.")
    else:
        enc_info = []
        for idx, c in enumerate(cat_cols, 1):
            sample_vals = ", ".join(df[c].dropna().astype(str).unique()[:3])
            enc_info.append({
                "No.": idx,
                "변수명": c,
                "고유값 수": df[c].nunique(),
                "샘플값": sample_vals,
                "전용 순서형 지원": "✅ 가능" if c in ORDINAL_MAPS else "-"
            })
        st.dataframe(pd.DataFrame(enc_info), use_container_width=True, hide_index=True)

        # 3-1. 전용 순서형 인코딩 (Ordinal Encoding)
        available_ordinal = [c for c in ORDINAL_MAPS.keys() if c in cat_cols]
        if available_ordinal:
            st.markdown("##### 🔹 전용 순서형 인코딩 (Ordinal Encoding)")
            st.caption("경력·학력·기업규모·연봉등급의 실제 크기/수준 순서대로 0, 1, 2... 숫자를 부여합니다.")
            
            with st.expander("📋 적용될 매핑 규칙 확인"):
                for col_name in available_ordinal:
                    rule_str = " → ".join([f"{k} ({v})" for k, v in ORDINAL_MAPS[col_name].items()])
                    st.markdown(f"- **`{col_name}`**: {rule_str}")

            target_ord_cols = st.multiselect(
                "순서형 인코딩을 적용할 변수 선택",
                options=available_ordinal,
                default=available_ordinal,
                key="ordinal_enc_cols"
            )
            if st.button("순서형 인코딩 실행"):
                if target_ord_cols:
                    for c in target_ord_cols:
                        mapped = apply_ordinal_mapping(df[c], ORDINAL_MAPS[c])
                        if mapped.isnull().any():
                            st.warning(f"'{c}' 변수에 정의되지 않은 값이 있어 일부가 결측(NaN)으로 변환되었습니다. 고유값 표기를 확인해 주세요.")
                        df[c] = mapped
                    st.session_state.df = df
                    st.session_state.encoding_done = True
                    reset_downstream_states()
                    st.rerun()
                else:
                    st.warning("순서형 인코딩할 변수를 선택해 주세요.")
        
        st.markdown("##### 🔹 일반 범주형 인코딩 (One-Hot / Label Encoding)")
        # 위 '순서형 인코딩'에서 선택된 변수는 일반 인코딩 목록에서 실시간 제외 (중복 선택 방지)
        selected_ord_cols = target_ord_cols if available_ordinal else []
        remaining_cat_cols = [
            c for c in df.select_dtypes(exclude=[np.number]).columns.tolist()
            if c not in selected_ord_cols
        ]
        enc_method = st.selectbox("인코딩 방법 선택", ["One-Hot Encoding", "Label Encoding"])
        target_enc_cols = st.multiselect(
            "인코딩할 변수 선택 (기본값: 순서형에서 선택되지 않은 나머지 변수)",
            options=remaining_cat_cols,
            default=remaining_cat_cols
        )
        
        if st.button("인코딩 실행"):
            if target_enc_cols:
                if enc_method == "One-Hot Encoding":
                    df = pd.get_dummies(df, columns=target_enc_cols, drop_first=True, dtype=int)
                else:
                    le = LabelEncoder()
                    for c in target_enc_cols:
                        df[c] = le.fit_transform(df[c].astype(str))
                st.session_state.df = df
                st.session_state.encoding_done = True
                reset_downstream_states()
                st.rerun()
            else:
                st.warning("인코딩할 변수를 선택해 주세요.")

# ---------------------------------------------------------
# 페이지 4: 데이터 분할
# ---------------------------------------------------------
elif menu == "4. 데이터 분할":
    st.title("✂️ Feature Selection 및 데이터 분할")
    
    if st.session_state.df is None:
        st.warning("⚠️ 먼저 '1. 메인 메뉴'에서 데이터 파일을 업로드해 주세요.")
        st.stop()
        
    df = st.session_state.df
    all_cols = df.columns.tolist()
    
    # 기능 1: Feature Selection
    st.subheader("1️⃣ Feature Selection (종속변수 및 독립변수 선택)")
    default_y_idx = all_cols.index("annual_salary_usd") if "annual_salary_usd" in all_cols else len(all_cols) - 1
    
    selected_y = st.selectbox("종속변수 (Y) 선택 (1개)", all_cols, index=default_y_idx)
    available_x = [c for c in all_cols if c != selected_y]
    
    default_x = st.session_state.feature_cols if (st.session_state.feature_cols and set(st.session_state.feature_cols).issubset(set(available_x))) else available_x
    selected_x = st.multiselect("독립변수 (X) 선택 (복수 선택 가능)", available_x, default=default_x)
    
    if st.button("Feature Selection 저장", type="primary"):
        if not selected_x:
            st.error("독립변수(X)를 최소 1개 이상 선택해야 합니다.")
        else:
            st.session_state.target_col = selected_y
            st.session_state.feature_cols = selected_x
            st.session_state.feature_saved = True
            st.session_state.split_done = False
            st.rerun()
            
    if st.session_state.feature_saved:
        st.success(f"✅ 저장 완료! 종속변수(Y): `{st.session_state.target_col}` / 독립변수(X): `{len(st.session_state.feature_cols)}개`")
            
    st.markdown("---")
    
    # 기능 2: 데이터 분할
    st.subheader("2️⃣ 학습 데이터 / 검증 데이터 분할")
    if not st.session_state.feature_saved:
        st.info("👆 먼저 위에서 'Feature Selection 저장' 버튼을 눌러 변수를 확정해 주세요.")
    else:
        split_ratio = st.radio(
            "학습 데이터 : 검증 데이터 분할 비율 선택",
            ["7:3 (학습 70% / 검증 30%)", "8:2 (학습 80% / 검증 20%)"],
            horizontal=True
        )
        test_size = 0.3 if split_ratio.startswith("7:3") else 0.2
        
        if st.button("데이터 분할 실행", type="primary"):
            try:
                X = df[st.session_state.feature_cols].copy()
                y = df[st.session_state.target_col].copy()
                
                cat_in_x = X.select_dtypes(exclude=[np.number]).columns.tolist()
                if cat_in_x:
                    X = pd.get_dummies(X, columns=cat_in_x, drop_first=True, dtype=int)
                
                if X.isnull().sum().sum() > 0 or y.isnull().sum() > 0:
                    st.error("데이터에 결측치가 남아있습니다. '3. 데이터 전처리' 페이지에서 결측치를 먼저 처리해 주세요.")
                    st.stop()
                    
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=42
                )
                
                st.session_state.X_train = X_train
                st.session_state.X_test = X_test
                st.session_state.y_train = y_train
                st.session_state.y_test = y_test
                st.session_state.split_done = True
                st.session_state.model_results = {}
                st.session_state.model_train_results = {}
                st.session_state.model_predictions = {}
                
                st.rerun()
            except Exception as e:
                st.error(f"데이터 분할 중 오류가 발생했습니다: {e}")

        if st.session_state.split_done:
            st.success(f"✅ 데이터 분할 완료! 학습 데이터: {len(st.session_state.X_train):,}행, 검증 데이터: {len(st.session_state.X_test):,}행")

# ---------------------------------------------------------
# 페이지 5: 모델 학습
# ---------------------------------------------------------
elif menu == "5. 모델 학습":
    st.title("🤖 머신러닝 & 딥러닝 회귀 모델 학습")
    
    if st.session_state.df is None:
        st.error("🚫 필수 작업 미완료: '1. 메인 메뉴'에서 데이터를 먼저 업로드해 주세요.")
        st.stop()
    if st.session_state.df.isnull().sum().sum() > 0:
        st.error("🚫 필수 작업 미완료: '3. 데이터 전처리'에서 결측치 처리를 먼저 완료해 주세요.")
        st.stop()
    if not st.session_state.split_done:
        st.error("🚫 필수 작업 미완료: '4. 데이터 분할'에서 Feature Selection 및 데이터 분할을 먼저 실행해 주세요.")
        st.stop()
        
    X_train = st.session_state.X_train
    X_test = st.session_state.X_test
    y_train = st.session_state.y_train
    y_test = st.session_state.y_test
    
    st.info("학습할 알고리즘 버튼을 클릭하면 해당 모델의 하이퍼파라미터 설정창이 나타납니다. (학습 결과는 다른 탭 이동 후에도 유지됩니다.)")
    
    if "active_model_tab" not in st.session_state:
        st.session_state.active_model_tab = None
        
    b1, b2, b3 = st.columns(3)
    if b1.button("📈 Linear Regression (선형 회귀)", use_container_width=True):
        st.session_state.active_model_tab = "Linear Regression"
    if b2.button("🌳 Decision Tree (의사결정 나무)", use_container_width=True):
        st.session_state.active_model_tab = "Decision Tree"
    if b3.button("🧠 DNN (MLP / ANN)", use_container_width=True):
        st.session_state.active_model_tab = "DNN (MLP)"
        
    st.markdown("---")
    
    # 기능 1: 선형 회귀 분석 (Linear Regression)
    if st.session_state.active_model_tab == "Linear Regression":
        st.subheader("📈 선형 회귀 분석 (Linear Regression) 파라미터 설정")
        c_lr1, c_lr2, c_lr3 = st.columns(3)
        fit_intercept_lr = c_lr1.selectbox("Fit Intercept (절편 계산 여부)", [True, False], index=0, key="lr_fit_intercept")
        positive_lr = c_lr2.selectbox("Positive (회귀계수 양수 제약)", [False, True], index=0, key="lr_positive")
        scale_lr = c_lr3.selectbox("Feature Scaling (표준화 적용)", [True, False], index=0, key="lr_scale")
        
        if st.button("🚀 Linear Regression 모델 학습", type="primary"):
            with st.spinner("모델 학습 중..."):
                if scale_lr:
                    scaler = StandardScaler()
                    X_tr_proc = scaler.fit_transform(X_train)
                    X_te_proc = scaler.transform(X_test)
                else:
                    X_tr_proc = X_train
                    X_te_proc = X_test
                    
                model = LinearRegression(
                    fit_intercept=fit_intercept_lr,
                    positive=positive_lr
                )
                model.fit(X_tr_proc, y_train)
                train_preds = model.predict(X_tr_proc)
                test_preds = model.predict(X_te_proc)
                
                train_metrics = calculate_regression_metrics(y_train, train_preds)
                test_metrics = calculate_regression_metrics(y_test, test_preds)
                
                st.session_state.model_train_results["Linear Regression"] = train_metrics
                st.session_state.model_results["Linear Regression"] = test_metrics
                st.session_state.model_predictions["Linear Regression"] = pd.DataFrame({
                    "실제 연봉(USD)": np.round(y_test.values, 2),
                    "예측 연봉(USD)": np.round(test_preds, 2),
                    "오차(실제-예측)": np.round(y_test.values - test_preds, 2)
                })
                
        if "Linear Regression" in st.session_state.model_results:
            st.success("✅ Linear Regression 학습 결과 (과학습 여부 비교)")
            comp_df = pd.DataFrame(
                [
                    st.session_state.model_train_results["Linear Regression"],
                    st.session_state.model_results["Linear Regression"]
                ],
                index=["학습 데이터셋 (Train)", "검증 데이터셋 (Validation)"]
            )
            st.dataframe(comp_df, use_container_width=True)
                
    # 기능 2: 의사결정 나무 (Decision Tree Regressor)
    elif st.session_state.active_model_tab == "Decision Tree":
        st.subheader("🌳 의사결정 나무 (Decision Tree Regressor) 하이퍼파라미터 설정")
        max_depth_dt = st.slider("Max Depth (트리 최대 깊이)", min_value=1, max_value=30, value=7, step=1, key="dt_max_depth")
        min_samples_split_dt = st.slider("Min Samples Split (노드 분할 최소 샘플 수)", min_value=2, max_value=50, value=5, step=1, key="dt_min_samples")
        criterion_dt = st.selectbox("Criterion (분할 기준)", ["squared_error", "friedman_mse", "absolute_error", "poisson"], key="dt_criterion")
        
        if st.button("🚀 Decision Tree 모델 학습", type="primary"):
            with st.spinner("모델 학습 중..."):
                model = DecisionTreeRegressor(
                    max_depth=max_depth_dt,
                    min_samples_split=min_samples_split_dt,
                    criterion=criterion_dt,
                    random_state=42
                )
                model.fit(X_train, y_train)
                train_preds = model.predict(X_train)
                test_preds = model.predict(X_test)
                
                train_metrics = calculate_regression_metrics(y_train, train_preds)
                test_metrics = calculate_regression_metrics(y_test, test_preds)
                
                st.session_state.model_train_results["Decision Tree"] = train_metrics
                st.session_state.model_results["Decision Tree"] = test_metrics
                st.session_state.model_predictions["Decision Tree"] = pd.DataFrame({
                    "실제 연봉(USD)": np.round(y_test.values, 2),
                    "예측 연봉(USD)": np.round(test_preds, 2),
                    "오차(실제-예측)": np.round(y_test.values - test_preds, 2)
                })
                
        if "Decision Tree" in st.session_state.model_results:
            st.success("✅ Decision Tree 학습 결과 (과학습 여부 비교)")
            comp_df = pd.DataFrame(
                [
                    st.session_state.model_train_results["Decision Tree"],
                    st.session_state.model_results["Decision Tree"]
                ],
                index=["학습 데이터셋 (Train)", "검증 데이터셋 (Validation)"]
            )
            st.dataframe(comp_df, use_container_width=True)
                
    # 기능 3: 인공신경망 (ANN / DNN)
    elif st.session_state.active_model_tab == "DNN (MLP)":
        st.subheader("🧠 인공신경망 (ANN / DNN) 하이퍼파라미터 설정")
        
        col_nn1, col_nn2 = st.columns(2)
        with col_nn1:
            hidden_layer_str = st.selectbox(
                "Hidden Layers (은닉층 구조 - 추천값 기본)",
                ["(100, 50) [추천]", "(64, 32)", "(128, 64, 32)", "(100,)", "(256, 128)"],
                index=0,
                key="nn_layers"
            )
            alpha_nn = st.slider("Alpha 값 (L2 규제 강도)", min_value=0.0001, max_value=0.1, value=0.001, step=0.0005, format="%.4f", key="nn_alpha")
            lr_init_nn = st.slider("Learning Rate Init (초기 학습률)", min_value=0.0001, max_value=0.05, value=0.001, step=0.0005, format="%.4f", key="nn_lr")
            
        with col_nn2:
            max_iter_nn = st.slider("Max Iter (최대 학습 에포크)", min_value=100, max_value=1500, value=300, step=50, key="nn_iter")
            activation_nn = st.selectbox("Activation (활성화 함수 - 추천값 기본)", ["relu", "tanh", "logistic"], index=0, key="nn_act")
            batch_size_str = st.selectbox("Batch Size (배치 크기 - 추천값 기본)", ["auto", "32", "64", "128", "256"], index=1, key="nn_batch")
            
        layer_map = {
            "(100, 50) [추천]": (100, 50),
            "(64, 32)": (64, 32),
            "(128, 64, 32)": (128, 64, 32),
            "(100,)": (100,),
            "(256, 128)": (256, 128)
        }
        hidden_layers = layer_map[hidden_layer_str]
        batch_size = "auto" if batch_size_str == "auto" else int(batch_size_str)
        
        if st.button("🚀 DNN (MLP) 모델 학습", type="primary"):
            with st.spinner("신경망 모델 학습 중... 잠시만 기다려 주세요."):
                scaler = StandardScaler()
                X_tr_scaled = scaler.fit_transform(X_train)
                X_te_scaled = scaler.transform(X_test)
                
                model = MLPRegressor(
                    hidden_layer_sizes=hidden_layers,
                    alpha=alpha_nn,
                    learning_rate_init=lr_init_nn,
                    max_iter=max_iter_nn,
                    activation=activation_nn,
                    batch_size=batch_size,
                    random_state=42
                )
                model.fit(X_tr_scaled, y_train)
                train_preds = model.predict(X_tr_scaled)
                test_preds = model.predict(X_te_scaled)
                
                train_metrics = calculate_regression_metrics(y_train, train_preds)
                test_metrics = calculate_regression_metrics(y_test, test_preds)
                
                st.session_state.model_train_results["DNN (MLP)"] = train_metrics
                st.session_state.model_results["DNN (MLP)"] = test_metrics
                st.session_state.model_predictions["DNN (MLP)"] = pd.DataFrame({
                    "실제 연봉(USD)": np.round(y_test.values, 2),
                    "예측 연봉(USD)": np.round(test_preds, 2),
                    "오차(실제-예측)": np.round(y_test.values - test_preds, 2)
                })
                
        if "DNN (MLP)" in st.session_state.model_results:
            st.success("✅ DNN (MLP) 학습 결과 (과학습 여부 비교)")
            comp_df = pd.DataFrame(
                [
                    st.session_state.model_train_results["DNN (MLP)"],
                    st.session_state.model_results["DNN (MLP)"]
                ],
                index=["학습 데이터셋 (Train)", "검증 데이터셋 (Validation)"]
            )
            st.dataframe(comp_df, use_container_width=True)

# ---------------------------------------------------------
# 페이지 6: 결과 분석
# ---------------------------------------------------------
elif menu == "6. 결과 분석":
    st.title("📊 모델 성능 비교 및 결과 분석")
    
    if not st.session_state.model_results:
        st.warning("⚠️ 아직 학습된 모델이 없습니다. '5. 모델 학습' 페이지에서 최소 1개 이상의 모델을 학습시켜 주세요.")
        st.stop()
        
    st.subheader("1️⃣ 모델 간 성능 지표 비교표 (검증 데이터 기준)")
    results_df = pd.DataFrame.from_dict(st.session_state.model_results, orient="index")
    results_df.index.name = "모델명"
    results_df_reset = results_df.reset_index()
    
    st.dataframe(results_df_reset, use_container_width=True, hide_index=True)
    
    st.subheader("2️⃣ 모델별 오차 지표 시각적 비교 (전체 지표)")
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        fig_abs = px.bar(
            results_df_reset.melt(id_vars="모델명", value_vars=["ME", "RMSE", "MAE"], var_name="평가지표", value_name="오차값(USD)"),
            x="모델명", y="오차값(USD)", color="평가지표", barmode="group",
            title="금액 기준 오차 지표 (ME, RMSE, MAE)"
        )
        st.plotly_chart(fig_abs, use_container_width=True, config={"displaylogo": False})
        
    with col_chart2:
        fig_pct = px.bar(
            results_df_reset.melt(id_vars="모델명", value_vars=["MPE (%)", "MAPE (%)"], var_name="평가지표", value_name="오차율(%)"),
            x="모델명", y="오차율(%)", color="평가지표", barmode="group",
            title="비율 기준 오차 지표 (MPE %, MAPE %)"
        )
        st.plotly_chart(fig_pct, use_container_width=True, config={"displaylogo": False})
    
    st.markdown("---")

    st.subheader("3️⃣ 모델별 상세 예측 결과 (실제 연봉 vs 예측 연봉)")
    trained_models = list(st.session_state.model_predictions.keys())
    selected_detail_model = st.selectbox("상세 예측 결과를 확인할 모델을 선택하세요:", trained_models)
    
    if selected_detail_model:
        detail_df = st.session_state.model_predictions[selected_detail_model]
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    st.subheader("4️⃣ 성능 비교 결과 내보내기")
    csv_data = results_df_reset.to_csv(index=False).encode("utf-8-sig")
    
    st.download_button(
        label="📥 모델 성능 비교표 CSV 다운로드",
        data=csv_data,
        file_name="ai_salary_model_comparison.csv",
        mime="text/csv",
        type="primary"
    )
