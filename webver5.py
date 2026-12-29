import streamlit as st
import hmac
import io
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.neural_network import MLPRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 한글 깨짐 방지(가능한 폰트 자동 선택)
plt.rcParams["axes.unicode_minus"] = False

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
        section[data-testid="stSidebar"],
        [data-testid="stSidebar"] > div:first-child {
            background-color: #F3E8FF !important;
            border-right: 1px solid #E2D1F9 !important;
        }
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
        .main .block-container {
            background-color: rgba(255, 255, 255, 0.86);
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

# ---------------------------------------------------------
# 비밀번호 인증 (st.secrets["app_password"] 설정 시 작동)
# ---------------------------------------------------------
def check_password():
    if "app_password" not in st.secrets:
        return True

    def password_entered():
        if hmac.compare_digest(st.session_state["password_input"], st.secrets["app_password"]):
            st.session_state["password_correct"] = True
            del st.session_state["password_input"]
        else:
            st.session_state["password_correct"] = False

    if st.session_state.get("password_correct", False):
        return True

    st.title("🔒 AI 직무 연봉 예측 시스템")
    st.info("접속 권한 확인을 위해 비밀번호를 입력해 주세요.")
    st.text_input("비밀번호", type="password", on_change=password_entered, key="password_input")
    if "password_correct" in st.session_state and not st.session_state["password_correct"]:
        st.error("😕 비밀번호가 올바르지 않습니다. 다시 입력해 주세요.")
    return False

if not check_password():
    st.stop()

# ---------------------------------------------------------
# 세션 상태 초기화
# ---------------------------------------------------------
def init_session_state():
    defaults = {
        "raw_df": None,
        "df": None,
        "file_name": None,
        "target_col": "annual_salary_usd",
        "feature_cols": [],
        "feature_saved": False,
        "split_done": False,
        "train_df": None,
        "test_df": None,
        "X_train": None,
        "X_test": None,
        "y_train": None,
        "y_test": None,
        "missing_done": False,
        "outlier_done": False,
        "outlier_processed_cols": [],
        "outlier_history": [],
        "encoding_done": False,
        "model_results": {},
        "model_train_results": {},
        "model_predictions": {},
        "model_importances": {},
        "trained_models": {},
        "trained_scalers": {},
        "active_model_tab": None
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

init_session_state()

# ---------------------------------------------------------
# 유틸리티 함수
# ---------------------------------------------------------
def generate_sample_ai_jobs(n_rows=500, seed=42):
    rng = np.random.default_rng(seed)
    job_titles = ["AI Engineer", "Data Scientist", "ML Engineer", "AI Architect", "LLM Engineer", "Research Scientist", "Data Analyst"]
    job_categories = ["AI Engineering", "Data Science", "Research", "Generative AI", "Analytics"]
    exp_levels = ["Entry (0-2 yrs)", "Mid (3-5 yrs)", "Senior (6-9 yrs)", "Lead (10+ yrs)"]
    edu_levels = ["Bootcamp/Self-taught", "Associate's", "Bachelor's", "Master's", "PhD"]
    comp_sizes = ["Startup (1-50)", "SME (51-500)", "Mid-size (501-5000)", "Enterprise (5000+)", "Big Tech (FAANG+)"]
    remote_types = ["On-site", "Hybrid", "Fully Remote"]
    cities = ["San Francisco", "New York", "London", "Seoul", "Berlin", "Toronto", "Singapore"]
    countries = ["USA", "UK", "South Korea", "Germany", "Canada", "Singapore"]
    industries = ["Technology", "Finance", "Healthcare", "E-commerce", "Consulting", "Manufacturing"]

    exp = rng.choice(exp_levels, size=n_rows, p=[0.22, 0.35, 0.28, 0.15])
    edu = rng.choice(edu_levels, size=n_rows, p=[0.05, 0.08, 0.42, 0.32, 0.13])
    size = rng.choice(comp_sizes, size=n_rows, p=[0.15, 0.22, 0.28, 0.22, 0.13])
    remote = rng.choice(remote_types, size=n_rows, p=[0.28, 0.42, 0.30])
    title = rng.choice(job_titles, size=n_rows)

    exp_score = pd.Series(exp).map({k: i for i, k in enumerate(exp_levels)}).values
    size_score = pd.Series(size).map({k: i for i, k in enumerate(comp_sizes)}).values
    edu_score = pd.Series(edu).map({k: i for i, k in enumerate(edu_levels)}).values
    is_llm = rng.integers(0, 2, size=n_rows)
    years_exp = np.clip(exp_score * 3 + rng.normal(1.5, 1.8, size=n_rows), 0, 20).round(1)

    base_salary = 75000 + exp_score * 38000 + size_score * 16000 + edu_score * 6000 + is_llm * 12000 + years_exp * 2200
    noise = rng.normal(0, 14000, size=n_rows)
    salary = np.clip(base_salary + noise, 45000, 380000).round(2)
    outlier_idx = rng.choice(n_rows, size=max(5, n_rows // 60), replace=False)
    salary[outlier_idx] = salary[outlier_idx] * rng.choice([1.85, 0.35], size=len(outlier_idx))

    salary_tier = pd.cut(
        salary,
        bins=[0, 100000, 150000, 200000, 300000, 1e9],
        labels=["Entry (<$100k)", "Mid ($100-150k)", "Upper-Mid ($150-200k)", "Senior ($200-300k)", "Elite (>$300k)"]
    ).astype(str)

    df_sample = pd.DataFrame({
        "job_id": [f"JOB_{i+1:04d}" for i in range(n_rows)],
        "job_title": title,
        "job_category": rng.choice(job_categories, size=n_rows),
        "experience_level": exp,
        "years_of_experience": years_exp,
        "education_required": edu,
        "annual_salary_usd": salary.round(2),
        "salary_min_usd": (salary * 0.88).round(2),
        "salary_max_usd": (salary * 1.15).round(2),
        "city": rng.choice(cities, size=n_rows),
        "country": rng.choice(countries, size=n_rows),
        "remote_work": remote,
        "company_size": size,
        "industry": rng.choice(industries, size=n_rows),
        "required_skills": rng.choice(["Python|PyTorch|SQL", "Python|NLP|LLM", "Python|Spark|AWS", "R|Python|Tableau"], size=n_rows),
        "ai_salary_premium_pct": np.clip(rng.normal(22, 8, size=n_rows), 5, 55).round(1),
        "demand_score": np.clip(rng.normal(72, 14, size=n_rows), 20, 100).round(1),
        "demand_growth_yoy_pct": np.clip(rng.normal(18, 10, size=n_rows), -10, 60).round(1),
        "benefits_score_10": np.clip(rng.normal(7.2, 1.4, size=n_rows), 2, 10).round(1),
        "posting_year": rng.choice([2025, 2026], size=n_rows),
        "posting_month": rng.integers(1, 13, size=n_rows),
        "is_senior": (exp_score >= 2).astype(int),
        "is_remote_friendly": pd.Series(remote).isin(["Hybrid", "Fully Remote"]).astype(int).values,
        "is_llm_role": is_llm,
        "salary_tier": salary_tier
    })
    return df_sample

def calculate_regression_metrics(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    me = np.mean(y_true - y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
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

def reset_after_data_change():
    st.session_state.feature_saved = False
    st.session_state.feature_cols = []
    st.session_state.split_done = False
    st.session_state.train_df = None
    st.session_state.test_df = None
    st.session_state.X_train = None
    st.session_state.X_test = None
    st.session_state.y_train = None
    st.session_state.y_test = None
    st.session_state.missing_done = False
    st.session_state.outlier_done = False
    st.session_state.outlier_processed_cols = []
    st.session_state.outlier_history = []
    st.session_state.encoding_done = False
    st.session_state.model_results = {}
    st.session_state.model_train_results = {}
    st.session_state.model_predictions = {}
    st.session_state.model_importances = {}
    st.session_state.trained_models = {}
    st.session_state.trained_scalers = {}

def sync_xy_from_split():
    """분할 및 전처리 후 선택된 Feature Selection 기준으로 X, y를 동기화"""
    if st.session_state.train_df is None or st.session_state.test_df is None:
        return
    target = st.session_state.target_col
    if target not in st.session_state.train_df.columns:
        return

    train_df = st.session_state.train_df.copy()
    test_df = st.session_state.test_df.copy()

    if st.session_state.feature_saved and st.session_state.feature_cols:
        feat_cols = [c for c in st.session_state.feature_cols if c in train_df.columns and c != target]
    else:
        feat_cols = [c for c in train_df.columns if c != target]

    X_tr = train_df[feat_cols].copy()
    X_te = test_df[feat_cols].copy()
    cat_cols = X_tr.select_dtypes(exclude=[np.number]).columns.tolist()
    if cat_cols:
        combined = pd.concat([X_tr, X_te], keys=["tr", "te"])
        combined = pd.get_dummies(combined, columns=cat_cols, drop_first=True, dtype=int)
        X_tr = combined.xs("tr")
        X_te = combined.xs("te")

    st.session_state.X_train = X_tr
    st.session_state.X_test = X_te
    st.session_state.y_train = train_df[target].copy()
    st.session_state.y_test = test_df[target].copy()

def compute_outlier_bounds(series, criterion, p_low=1.0, p_high=99.0, z_thresh=3.0):
    s = series.dropna()
    if criterion.startswith("IQR"):
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        return q1 - 1.5 * iqr, q3 + 1.5 * iqr
    elif criterion.startswith("Percentile"):
        return s.quantile(p_low / 100.0), s.quantile(p_high / 100.0)
    else:
        mean, std = s.mean(), s.std()
        if std == 0 or np.isnan(std):
            return s.min(), s.max()
        return mean - z_thresh * std, mean + z_thresh * std

def draw_nn_architecture_pdf(layer_sizes, activation_name):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis("off")
    n_layers = len(layer_sizes)
    h_spacing = 0.8 / float(max(n_layers - 1, 1))
    left_margin = 0.1

    node_positions = []
    for i, real_size in enumerate(layer_sizes):
        display_n = min(real_size, 10)
        layer_top = 0.5 + (display_n - 1) * 0.04
        x = left_margin + i * h_spacing
        positions = [(x, layer_top - j * 0.08) for j in range(display_n)]
        node_positions.append(positions)

    for i in range(n_layers - 1):
        for (x1, y1) in node_positions[i]:
            for (x2, y2) in node_positions[i + 1]:
                ax.plot([x1, x2], [y1, y2], color="#CBD5E1", linewidth=0.7, zorder=1)

    layer_labels = ["Input"] + [f"Hidden {k}" for k in range(1, n_layers - 1)] + ["Output"]
    colors = ["#6366F1"] + ["#8B5CF6"] * (n_layers - 2) + ["#14B8A6"]
    for i, positions in enumerate(node_positions):
        for (x, y) in positions:
            ax.add_patch(plt.Circle((x, y), 0.025, color=colors[i], ec="white", lw=1.2, zorder=2))
        ax.text(positions[0][0], 0.94, f"{layer_labels[i]}\n({layer_sizes[i]} nodes)", ha="center", va="top", fontsize=9, fontweight="bold", color="#1E293B")
        if layer_sizes[i] > 10:
            ax.text(positions[-1][0], positions[-1][1] - 0.06, "⋮ (truncated)", ha="center", fontsize=8, color="#64748B")

    ax.set_title(f"Neural Network Architecture (Activation: {activation_name})", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return fig

def generate_report_pdf_bytes(report_lines):
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        fig, ax = plt.subplots(figsize=(8.27, 11.69))
        ax.axis("off")
        y = 0.95
        for line in report_lines:
            if y < 0.08:
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
                fig, ax = plt.subplots(figsize=(8.27, 11.69))
                ax.axis("off")
                y = 0.95
            is_header = line.startswith("##") or line.startswith("#")
            clean = line.replace("##", "").replace("#", "").strip()
            ax.text(
                0.05, y, clean,
                fontsize=12 if is_header else 9.5,
                fontweight="bold" if is_header else "normal",
                color="#1E293B" if is_header else "#334155",
                transform=ax.transAxes, va="top"
            )
            y -= 0.04 if is_header else 0.028
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
    buf.seek(0)
    return buf.getvalue()

# ---------------------------------------------------------
# 사이드바 구성 (분할 → 전처리 → Feature Selection)
# ---------------------------------------------------------
st.sidebar.title("💼 AI 직무 연봉 예측 시스템")
st.sidebar.markdown("---")

menu = st.sidebar.radio(
    "📌 메뉴 이동",
    [
        "1. 메인 메뉴 (데이터 업로드)",
        "2. 데이터 탐색 (EDA)",
        "3. 데이터 분할",
        "4. 데이터 전처리",
        "5. Feature Selection",
        "6. 모델 학습",
        "7. 결과 분석"
    ]
)

st.sidebar.markdown("---")
st.sidebar.subheader("📊 현재 파이프라인 상태")

if st.session_state.df is not None:
    st.sidebar.info(f"📁 파일: {st.session_state.file_name}")

    st.sidebar.markdown("**[1단계: 데이터 분할]**")
    if st.session_state.split_done:
        st.sidebar.success("✅ 데이터 분할 완료")
    else:
        st.sidebar.warning("⚠️ 데이터 분할 미실행")

    st.sidebar.markdown("**[2단계: 데이터 전처리]**")
    if st.session_state.missing_done:
        st.sidebar.success("✅ 결측치 처리 완료")
    else:
        st.sidebar.warning("⚠️ 결측치 처리 미실행")

    if st.session_state.outlier_done:
        st.sidebar.success(f"✅ 이상치 처리 완료 ({len(st.session_state.outlier_processed_cols)}개 변수)")
    else:
        st.sidebar.warning("⚠️ 이상치 처리 미실행")

    if st.session_state.encoding_done:
        st.sidebar.success("✅ 범주형 변수 변환 완료")
    else:
        st.sidebar.warning("⚠️ 범주형 변수 변환 미실행")

    st.sidebar.markdown("**[3단계: Feature Selection]**")
    if st.session_state.feature_saved:
        st.sidebar.success("✅ Feature Selection 저장 완료")
    else:
        st.sidebar.warning("⚠️ Feature Selection 미저장")
else:
    st.sidebar.error("❌ 데이터 미업로드")

# ---------------------------------------------------------
# 페이지 1: 메인 메뉴 (기존 3열 카드 대시보드 유지)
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
                AI 직무 채용 데이터를 업로드하거나 샘플 데이터를 생성하여, 탐색·분할·전처리·Feature Selection·모델 학습·성능 비교·보고서 생성까지 한 흐름으로 수행할 수 있는 데이터 분석 앱입니다.
            </p>
            <div style="display: flex; flex-wrap: wrap; gap: 0.5rem;">
                <span style="background: rgba(255,255,255,0.20); padding: 0.35rem 0.85rem; border-radius: 999px; font-size: 0.82rem; font-weight: 600;">EDA</span>
                <span style="background: rgba(255,255,255,0.20); padding: 0.35rem 0.85rem; border-radius: 999px; font-size: 0.82rem; font-weight: 600;">Data Split First</span>
                <span style="background: rgba(255,255,255,0.20); padding: 0.35rem 0.85rem; border-radius: 999px; font-size: 0.82rem; font-weight: 600;">Preprocessing</span>
                <span style="background: rgba(255,255,255,0.20); padding: 0.35rem 0.85rem; border-radius: 999px; font-size: 0.82rem; font-weight: 600;">Tree & NN Diagram PDF</span>
                <span style="background: rgba(255,255,255,0.20); padding: 0.35rem 0.85rem; border-radius: 999px; font-size: 0.82rem; font-weight: 600;">ANOVA & Report</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("#### 주요 기능")
    st.caption("전용 순서형 인코딩과 과적합(Training/Validation) 동시 검증을 지원하는 AI 직무 연봉 회귀 분석 대시보드입니다.")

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
                    CSV/Excel 파일 업로드 및 샘플 데이터 생성을 통해 전체 데이터 미리보기와 기술 통계량을 즉시 확인합니다.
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
                <div style="font-size: 1.05rem; font-weight: 700; color: #1E1B4B; margin-bottom: 0.4rem;">분할 & 전처리</div>
                <div style="font-size: 0.88rem; color: #4B5563; line-height: 1.55;">
                    데이터 누수 방지를 위해 분할 후 결측치·이상치 2단계 미리보기 처리, 범주형 변수 변환 및 Feature Selection을 수행합니다.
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
                <div style="font-size: 1.05rem; font-weight: 700; color: #1E1B4B; margin-bottom: 0.4rem;">모델 비교 & 보고서</div>
                <div style="font-size: 0.88rem; color: #4B5563; line-height: 1.55;">
                    3종 회귀 모델 학습, 변수 중요도·모형 PDF 다운로드, ANOVA 검증 및 실무용 분석 보고서 PDF 출력을 지원합니다.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("<div style='margin-bottom: 1.2rem;'></div>", unsafe_allow_html=True)

    col_up, col_sample = st.columns([7, 3])
    with col_up:
        uploaded_file = st.file_uploader("데이터 파일 선택 (CSV, XLSX)", type=["csv", "xlsx", "xls"])
    with col_sample:
        st.markdown("<div style='margin-top: 1.7rem;'></div>", unsafe_allow_html=True)
        if st.button("🎲 샘플 데이터 생성 (500행)", type="primary", use_container_width=True):
            sample_df = generate_sample_ai_jobs(n_rows=500, seed=np.random.randint(1, 10000))
            st.session_state.raw_df = sample_df.copy()
            st.session_state.df = sample_df.copy()
            st.session_state.file_name = "sample_ai_jobs_500.csv (자동 생성)"
            reset_after_data_change()
            st.rerun()

    if uploaded_file is not None and st.session_state.file_name != uploaded_file.name:
        try:
            loaded_df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith(".csv") else pd.read_excel(uploaded_file)
            st.session_state.raw_df = loaded_df.copy()
            st.session_state.df = loaded_df.copy()
            st.session_state.file_name = uploaded_file.name
            reset_after_data_change()
            st.rerun()
        except Exception as e:
            st.error(f"파일을 읽는 중 오류가 발생했습니다: {e}")

    if st.session_state.df is not None:
        df = st.session_state.df
        c_ok, c_reset = st.columns([8, 2])
        c_ok.success(f"현재 로드된 데이터: **{st.session_state.file_name}**")
        if c_reset.button("🔄 원본 데이터로 초기화"):
            st.session_state.df = st.session_state.raw_df.copy()
            reset_after_data_change()
            st.rerun()

        st.subheader("1️⃣ 데이터 미리보기 (전체 데이터)")
        m1, m2 = st.columns(2)
        m1.metric("전체 행 수 (Rows)", f"{df.shape[0]:,} 행")
        m2.metric("전체 열 수 (Columns)", f"{df.shape[1]:,} 열")
        st.dataframe(df, use_container_width=True)

        st.subheader("2️⃣ 기술 통계량 (전체 변수)")
        st.dataframe(df.describe(include="all").T, use_container_width=True)
    else:
        st.info("👆 데이터 파일을 업로드하거나 오른쪽 **'샘플 데이터 생성'** 버튼을 눌러 바로 테스트해 보세요.")

# ---------------------------------------------------------
# 페이지 2: 데이터 탐색 (EDA)
# ---------------------------------------------------------
elif menu == "2. 데이터 탐색 (EDA)":
    st.title("🔍 데이터 탐색 (Exploratory Data Analysis)")
    if st.session_state.df is None:
        st.warning("⚠️ 먼저 '1. 메인 메뉴'에서 데이터를 업로드하거나 샘플 데이터를 생성해 주세요.")
        st.stop()

    df = st.session_state.df
    explicit_cat_cols = ["is_senior", "is_remote_friendly", "is_llm_role"]
    cat_cols, num_cols = [], []
    for c in df.columns:
        uniq = set(df[c].dropna().unique())
        if not pd.api.types.is_numeric_dtype(df[c]) or c in explicit_cat_cols or (uniq.issubset({0, 1}) and len(uniq) > 0):
            cat_cols.append(c)
        else:
            num_cols.append(c)
    all_cols = df.columns.tolist()

    # 1. 기초 정보
    st.subheader("1️⃣ 데이터 기초 정보")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("행 수", f"{df.shape[0]:,}")
    c2.metric("열 수", f"{df.shape[1]:,}")
    c3.metric("총 결측치 수", f"{df.isnull().sum().sum():,}")
    c4.metric("중복 행 수", f"{df.duplicated().sum():,}")

    st.markdown("---")

    # 2. 변수 상세 정보 표 & 원 그래프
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

    # 3. 변수 시각화 + 추천 변수 조합 안내
    st.subheader("3️⃣ 변수 시각화")
    st.caption("💡 각 그래프 우측 상단 툴바의 📷(카메라) 아이콘으로 이미지 다운로드, 양방향 화살표 아이콘으로 전체 보기(Full Screen)가 가능합니다.")

    graph_types = [
        "히스토그램", "박스 플롯", "산점도", "막대그래프", "선그래프",
        "색상-코드화된 산점도", "다중 패널 막대그래프", "산점도 매트릭스"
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
        x_col = st.selectbox("X축 변수", all_cols, index=all_cols.index("annual_salary_usd") if "annual_salary_usd" in all_cols else 0)
        fig = px.histogram(df_viz, x=x_col, marginal="box", title=f"{x_col} 히스토그램")
    elif selected_graph == "박스 플롯":
        a, b = st.columns(2)
        x_col = a.selectbox("X축 변수 (범주형 추천)", all_cols, index=all_cols.index(cat_cols[0]) if cat_cols else 0)
        y_col = b.selectbox("Y축 변수 (수치형 추천)", all_cols, index=all_cols.index("annual_salary_usd") if "annual_salary_usd" in all_cols else min(1, len(all_cols)-1))
        fig = px.box(df_viz, x=x_col, y=y_col, color=x_col, title=f"{x_col}별 {y_col} 박스 플롯")
    elif selected_graph == "산점도":
        a, b = st.columns(2)
        x_col = a.selectbox("X축 변수", all_cols, index=0)
        y_col = b.selectbox("Y축 변수", all_cols, index=all_cols.index("annual_salary_usd") if "annual_salary_usd" in all_cols else min(1, len(all_cols)-1))
        fig = px.scatter(df_viz, x=x_col, y=y_col, opacity=0.7, title=f"{x_col} vs {y_col}")
    elif selected_graph == "막대그래프":
        a, b = st.columns(2)
        x_col = a.selectbox("X축 변수", all_cols, index=all_cols.index(cat_cols[0]) if cat_cols else 0)
        y_col = b.selectbox("Y축 변수", all_cols, index=all_cols.index("annual_salary_usd") if "annual_salary_usd" in all_cols else 0)
        if pd.api.types.is_numeric_dtype(df[y_col]) and y_col not in cat_cols:
            agg_df = df_viz.groupby(x_col, as_index=False)[y_col].mean()
            fig = px.bar(agg_df, x=x_col, y=y_col, color=x_col, title=f"{x_col}별 평균 {y_col}")
        else:
            fig = px.bar(df_viz, x=x_col, y=y_col, title=f"{x_col} vs {y_col}")
    elif selected_graph == "선그래프":
        a, b = st.columns(2)
        x_col = a.selectbox("X축 변수", all_cols, index=all_cols.index("posting_year") if "posting_year" in all_cols else 0)
        y_col = b.selectbox("Y축 변수", all_cols, index=all_cols.index("annual_salary_usd") if "annual_salary_usd" in all_cols else 0)
        if pd.api.types.is_numeric_dtype(df[y_col]) and y_col not in cat_cols:
            agg_df = df_viz.groupby(x_col, as_index=False)[y_col].mean().sort_values(by=x_col)
            fig = px.line(agg_df, x=x_col, y=y_col, markers=True, title=f"{x_col}별 평균 {y_col}")
    elif selected_graph == "색상-코드화된 산점도":
        a, b, c = st.columns(3)
        x_col = a.selectbox("X축 변수", all_cols, index=0)
        y_col = b.selectbox("Y축 변수", all_cols, index=all_cols.index("annual_salary_usd") if "annual_salary_usd" in all_cols else min(1, len(all_cols)-1))
        color_col = c.selectbox("색상 구분(Color)", all_cols, index=all_cols.index(cat_cols[0]) if cat_cols else 0)
        fig = px.scatter(df_viz, x=x_col, y=y_col, color=color_col, opacity=0.75, title=f"{x_col} vs {y_col} (색상: {color_col})")
    elif selected_graph == "다중 패널 막대그래프":
        a, b, c = st.columns(3)
        x_col = a.selectbox("X축 변수", all_cols, index=all_cols.index(cat_cols[0]) if cat_cols else 0)
        y_col = b.selectbox("Y축 변수", all_cols, index=all_cols.index("annual_salary_usd") if "annual_salary_usd" in all_cols else 0)
        facet_col = c.selectbox("패널 분리(Facet)", all_cols, index=all_cols.index(cat_cols[1]) if len(cat_cols) > 1 else 0)
        if pd.api.types.is_numeric_dtype(df[y_col]) and y_col not in cat_cols:
            agg_df = df_viz.groupby([x_col, facet_col], as_index=False)[y_col].mean()
            fig = px.bar(agg_df, x=x_col, y=y_col, color=x_col, facet_col=facet_col, title=f"{facet_col}별 {x_col}의 평균 {y_col}")
        else:
            fig = px.bar(df_viz, x=x_col, y=y_col, facet_col=facet_col, title=f"{facet_col}별 {x_col} vs {y_col}")
    elif selected_graph == "산점도 매트릭스":
        mat_cols = st.multiselect("변수 선택 (2개 이상)", all_cols, default=num_cols[:4] if len(num_cols) >= 4 else num_cols)
        if len(mat_cols) >= 2:
            fig = px.scatter_matrix(df_viz, dimensions=mat_cols, title="산점도 매트릭스")
            fig.update_traces(diagonal_visible=False)

    if fig is not None:
        st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})

    st.markdown("---")

    # 4. 상관관계 히트맵 & 결측치 히트맵
    st.subheader("4️⃣ 상관관계 히트맵 & 결측치 히트맵")
    t1, t2 = st.tabs(["🔥 상관관계 히트맵", "🧩 결측치 히트맵"])
    with t1:
        num_all = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(num_all) >= 2:
            fig_corr = px.imshow(
                df[num_all].corr(),
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale="RdBu_r",
                zmin=-1, zmax=1,
                title="수치형 변수 간 상관관계 히트맵"
            )
            fig_corr.update_layout(height=600)
            st.plotly_chart(fig_corr, use_container_width=True, config={"displaylogo": False})
        else:
            st.info("상관관계 히트맵을 그리기 위한 수치형 변수가 2개 미만입니다.")
    with t2:
        fig_miss = px.imshow(
            df.isnull().astype(int),
            aspect="auto",
            zmin=0, zmax=1,
            color_continuous_scale=[[0, "#E8F4F8"], [1, "#E74C3C"]],
            title="데이터 결측치 분포 히트맵 (빨간색: 결측치, 하늘색: 정상 데이터)"
        )
        fig_miss.update_coloraxes(showscale=False)
        st.plotly_chart(fig_miss, use_container_width=True, config={"displaylogo": False})

# ---------------------------------------------------------
# 페이지 3: 데이터 분할 (1단계: 전체 데이터 먼저 분할)
# ---------------------------------------------------------
elif menu == "3. 데이터 분할":
    st.title("✂️ 데이터 분할 (학습용 / 검증용)")
    st.info("데이터 누수(Data Leakage)를 방지하기 위해 **전체 데이터를 먼저 분할**한 뒤 전처리와 Feature Selection을 진행합니다.")

    if st.session_state.df is None:
        st.warning("⚠️ 먼저 '1. 메인 메뉴'에서 데이터를 업로드해 주세요.")
        st.stop()

    df = st.session_state.df
    split_ratio = st.radio(
        "분할 비율 선택",
        ["7:3 (학습용 70% / 검증용 30%)", "8:2 (학습용 80% / 검증용 20%)"],
        horizontal=True
    )
    test_size = 0.3 if split_ratio.startswith("7:3") else 0.2

    if st.button("데이터 분할 실행", type="primary"):
        train_df, test_df = train_test_split(df.copy(), test_size=test_size, random_state=42)
        st.session_state.train_df = train_df.reset_index(drop=True)
        st.session_state.test_df = test_df.reset_index(drop=True)
        st.session_state.split_done = True
        st.session_state.missing_done = False
        st.session_state.outlier_done = False
        st.session_state.outlier_processed_cols = []
        st.session_state.outlier_history = []
        st.session_state.encoding_done = False
        st.session_state.feature_saved = False
        st.session_state.feature_cols = []
        st.rerun()

    if st.session_state.split_done:
        st.success(f"✅ 분할 완료! 학습용 데이터셋: {len(st.session_state.train_df):,}행 / 검증용 데이터셋: {len(st.session_state.test_df):,}행")

# ---------------------------------------------------------
# 페이지 4: 데이터 전처리 (2단계: 분할 데이터 기준)
# ---------------------------------------------------------
elif menu == "4. 데이터 전처리":
    st.title("🛠️ 데이터 전처리 (분할 데이터 기준)")
    if not st.session_state.split_done:
        st.warning("⚠️ 먼저 '3. 데이터 분할'을 완료해 주세요.")
        st.stop()

    train_df = st.session_state.train_df.copy()
    test_df = st.session_state.test_df.copy()

    # 1. 결측치 처리
    st.subheader("1️⃣ 결측치 처리")
    miss_tr = int(train_df.isnull().sum().sum())
    miss_te = int(test_df.isnull().sum().sum())
    if miss_tr + miss_te == 0:
        st.success("🎉 현재 학습용/검증용 데이터셋에 결측치가 없습니다.")
    else:
        st.warning(f"결측치 현황 — 학습용: {miss_tr}개 / 검증용: {miss_te}개")

    missing_method = st.selectbox("결측치 처리 방법", ["평균값 대체 (수치형)", "중앙값 대체 (수치형)", "최빈값 대체 (범주형)", "행 삭제"])
    if st.button("결측치 처리 실행", type="primary"):
        if missing_method == "평균값 대체 (수치형)":
            num_c = train_df.select_dtypes(include=[np.number]).columns
            means = train_df[num_c].mean()
            train_df[num_c] = train_df[num_c].fillna(means)
            test_df[num_c] = test_df[num_c].fillna(means)
        elif missing_method == "중앙값 대체 (수치형)":
            num_c = train_df.select_dtypes(include=[np.number]).columns
            meds = train_df[num_c].median()
            train_df[num_c] = train_df[num_c].fillna(meds)
            test_df[num_c] = test_df[num_c].fillna(meds)
        elif missing_method == "최빈값 대체 (범주형)":
            cat_c = train_df.select_dtypes(exclude=[np.number]).columns
            for c in cat_c:
                if not train_df[c].mode().empty:
                    m_val = train_df[c].mode()[0]
                    train_df[c] = train_df[c].fillna(m_val)
                    test_df[c] = test_df[c].fillna(m_val)
        else:
            train_df = train_df.dropna().reset_index(drop=True)
            test_df = test_df.dropna().reset_index(drop=True)
        st.session_state.train_df = train_df
        st.session_state.test_df = test_df
        st.session_state.missing_done = True
        sync_xy_from_split()
        st.rerun()

    st.markdown("---")

    # 2. 이상치 처리 (2단계 미리보기 & 중복 처리 방지)
    st.subheader("2️⃣ 이상치 처리 (2단계 미리보기 & 중복 처리 방지)")
    all_num_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
    available_out_cols = [c for c in all_num_cols if c not in st.session_state.outlier_processed_cols]

    if not available_out_cols:
        st.success("✅ 모든 수치형 변수의 이상치 처리가 완료되었습니다!")
    else:
        st.markdown("##### 단계 1: 이상치를 점검할 변수 선택 (원본 분포 확인)")
        selected_out_cols = st.multiselect("처리할 변수 선택 (이미 처리된 변수는 목록에서 자동 제거됨)", options=available_out_cols)

        if selected_out_cols:
            cols_ui = st.columns(min(len(selected_out_cols), 2))
            for idx, col in enumerate(selected_out_cols):
                with cols_ui[idx % 2]:
                    fig_orig = px.histogram(train_df, x=col, marginal="box", title=f"[원본 분포] {col}", color_discrete_sequence=["#6366F1"])
                    st.plotly_chart(fig_orig, use_container_width=True, config={"displaylogo": False})

            st.markdown("##### 단계 2: 이상치 기준·처리 방법 선택 (변경 후 분포 미리보기)")
            c_crit, c_act = st.columns(2)
            criterion = c_crit.selectbox("이상치 설정 기준", ["IQR 기준 (1.5 * IQR)", "Percentile 기준 (직접 입력)", "Z-score 기준 (표준점수)"])
            action = c_act.selectbox("이상치 처리 방법", ["Clipping (경계값으로 대체)", "Row Removal (이상치 행 삭제)"])

            p_low, p_high, z_thresh = 1.0, 99.0, 3.0
            if criterion.startswith("Percentile"):
                cp1, cp2 = st.columns(2)
                p_low = cp1.number_input("하위 백분위 경계 (%)", min_value=0.0, max_value=49.0, value=1.0, step=0.5)
                p_high = cp2.number_input("상위 백분위 경계 (%)", min_value=51.0, max_value=100.0, value=99.0, step=0.5)
            elif criterion.startswith("Z-score"):
                z_thresh = st.number_input("Z-score 임계값 (±)", min_value=1.0, max_value=6.0, value=3.0, step=0.1)

            preview_df = train_df.copy()
            bounds_map = {}
            for col in selected_out_cols:
                lb, ub = compute_outlier_bounds(train_df[col], criterion, p_low, p_high, z_thresh)
                bounds_map[col] = (lb, ub)
                if action.startswith("Clipping"):
                    preview_df[col] = preview_df[col].clip(lower=lb, upper=ub)
                else:
                    preview_df = preview_df[(preview_df[col] >= lb) & (preview_df[col] <= ub)]

            st.caption(f"미리보기 기준 예상 행 수: **{len(train_df):,}행 → {len(preview_df):,}행**")
            p_cols_ui = st.columns(min(len(selected_out_cols), 2))
            for idx, col in enumerate(selected_out_cols):
                with p_cols_ui[idx % 2]:
                    fig_prev = px.histogram(preview_df, x=col, marginal="box", title=f"[미리보기: 변경 후] {col}", color_discrete_sequence=["#14B8A6"])
                    st.plotly_chart(fig_prev, use_container_width=True, config={"displaylogo": False})

            if st.button("✅ 이상치 처리 실제 적용", type="primary"):
                for col in selected_out_cols:
                    lb, ub = bounds_map[col]
                    before_cnt = int(((train_df[col] < lb) | (train_df[col] > ub)).sum())
                    if action.startswith("Clipping"):
                        train_df[col] = train_df[col].clip(lower=lb, upper=ub)
                        test_df[col] = test_df[col].clip(lower=lb, upper=ub)
                    else:
                        train_df = train_df[(train_df[col] >= lb) & (train_df[col] <= ub)].reset_index(drop=True)
                    st.session_state.outlier_processed_cols.append(col)
                    st.session_state.outlier_history.append({
                        "변수명": col,
                        "기준": criterion,
                        "하한 경계": round(float(lb), 2),
                        "상한 경계": round(float(ub), 2),
                        "처리 방법": action,
                        "학습용 이상치 수": before_cnt
                    })
                st.session_state.train_df = train_df
                st.session_state.test_df = test_df
                st.session_state.outlier_done = True
                sync_xy_from_split()
                st.rerun()

    if st.session_state.outlier_history:
        st.markdown("##### 📋 이상치 처리 이력 요약표")
        st.dataframe(pd.DataFrame(st.session_state.outlier_history), use_container_width=True, hide_index=True)

    st.markdown("---")

    # 3. 범주형 변수 변환
    st.subheader("3️⃣ 범주형 변수 변환 [선택 사항]")
    ORDINAL_MAPS = {
        "experience_level": {"Entry (0-2 yrs)": 0, "Mid (3-5 yrs)": 1, "Senior (6-9 yrs)": 2, "Lead (10+ yrs)": 3},
        "education_required": {"Bootcamp/Self-taught": 0, "Associate's": 1, "Bachelor's": 2, "Master's": 3, "PhD": 4},
        "company_size": {"Startup (1-50)": 0, "SME (51-500)": 1, "Mid-size (501-5000)": 2, "Enterprise (5000+)": 3, "Big Tech (FAANG+)": 4},
        "salary_tier": {"Entry (<$100k)": 0, "Mid ($100-150k)": 1, "Upper-Mid ($150-200k)": 2, "Senior ($200-300k)": 3, "Elite (>$300k)": 4},
    }
    cat_cols = train_df.select_dtypes(exclude=[np.number]).columns.tolist()
    if not cat_cols:
        st.info("변환할 범주형 변수가 없습니다.")
    else:
        avail_ord = [c for c in ORDINAL_MAPS if c in cat_cols]
        target_ord = st.multiselect("전용 순서형 변환 (Ordinal Encoding) 대상", avail_ord, default=avail_ord)
        if avail_ord and st.button("순서형 변환 실행"):
            for c in target_ord:
                mp = ORDINAL_MAPS[c]
                train_df[c] = train_df[c].astype(str).str.strip().map(mp).fillna(0)
                test_df[c] = test_df[c].astype(str).str.strip().map(mp).fillna(0)
            st.session_state.train_df = train_df
            st.session_state.test_df = test_df
            st.session_state.encoding_done = True
            sync_xy_from_split()
            st.rerun()

        rem_cats = [c for c in train_df.select_dtypes(exclude=[np.number]).columns.tolist() if c not in target_ord]
        enc_method = st.selectbox("일반 범주형 변환 방법", ["One-Hot Encoding", "Label Encoding"])
        target_enc = st.multiselect("일반 범주형 변환 대상", rem_cats, default=rem_cats)
        if st.button("일반 범주형 변환 실행"):
            if target_enc:
                if enc_method == "One-Hot Encoding":
                    combined = pd.concat([train_df, test_df], keys=["tr", "te"])
                    combined = pd.get_dummies(combined, columns=target_enc, drop_first=True, dtype=int)
                    train_df = combined.xs("tr").reset_index(drop=True)
                    test_df = combined.xs("te").reset_index(drop=True)
                else:
                    for c in target_enc:
                        le = LabelEncoder()
                        le.fit(pd.concat([train_df[c], test_df[c]]).astype(str))
                        train_df[c] = le.transform(train_df[c].astype(str))
                        test_df[c] = le.transform(test_df[c].astype(str))
                st.session_state.train_df = train_df
                st.session_state.test_df = test_df
                st.session_state.encoding_done = True
                sync_xy_from_split()
                st.rerun()

# ---------------------------------------------------------
# 페이지 5: Feature Selection (3단계: 전처리 완료 후 변수 확정)
# ---------------------------------------------------------
elif menu == "5. Feature Selection":
    st.title("🎯 Feature Selection (종속변수 및 독립변수 선택)")
    if not st.session_state.split_done:
        st.warning("⚠️ 먼저 '3. 데이터 분할'과 '4. 데이터 전처리'를 진행해 주세요.")
        st.stop()

    train_df = st.session_state.train_df
    all_cols = train_df.columns.tolist()
    default_y_idx = all_cols.index("annual_salary_usd") if "annual_salary_usd" in all_cols else len(all_cols) - 1

    selected_y = st.selectbox("종속변수 (Y) 선택", all_cols, index=default_y_idx)
    available_x = [c for c in all_cols if c != selected_y]
    default_x = st.session_state.feature_cols if (st.session_state.feature_cols and set(st.session_state.feature_cols).issubset(set(available_x))) else available_x
    selected_x = st.multiselect("독립변수 (X) 선택", available_x, default=default_x)

    if st.button("Feature Selection 저장", type="primary"):
        if not selected_x:
            st.error("독립변수(X)를 최소 1개 이상 선택하세요.")
        else:
            st.session_state.target_col = selected_y
            st.session_state.feature_cols = selected_x
            st.session_state.feature_saved = True
            sync_xy_from_split()
            st.rerun()

    if st.session_state.feature_saved:
        st.success(f"✅ 저장 완료! 종속변수(Y): `{st.session_state.target_col}` / 독립변수(X): `{len(st.session_state.feature_cols)}개`")

# ---------------------------------------------------------
# 페이지 6: 모델 학습
# ---------------------------------------------------------
elif menu == "6. 모델 학습":
    st.title("🤖 머신러닝 & 딥러닝 회귀 모델 학습")
    if not st.session_state.split_done:
        st.error("🚫 '3. 데이터 분할'을 먼저 완료해 주세요.")
        st.stop()
    if not st.session_state.feature_saved:
        st.error("🚫 '5. Feature Selection'을 먼저 저장해 주세요.")
        st.stop()

    sync_xy_from_split()
    X_train, X_test = st.session_state.X_train, st.session_state.X_test
    y_train, y_test = st.session_state.y_train, st.session_state.y_test

    if X_train.isnull().sum().sum() > 0 or y_train.isnull().sum() > 0:
        st.error("🚫 결측치가 남아있습니다. '4. 데이터 전처리'에서 결측치 처리를 먼저 완료해 주세요.")
        st.stop()

    b1, b2, b3 = st.columns(3)
    if b1.button("📈 Linear Regression (선형 회귀)", use_container_width=True):
        st.session_state.active_model_tab = "Linear Regression"
    if b2.button("🌳 Decision Tree (의사결정 나무)", use_container_width=True):
        st.session_state.active_model_tab = "Decision Tree"
    if b3.button("🧠 DNN (MLP / ANN)", use_container_width=True):
        st.session_state.active_model_tab = "DNN (MLP)"
    st.markdown("---")

    # 1. 선형 회귀
    if st.session_state.active_model_tab == "Linear Regression":
        st.subheader("📈 선형 회귀 분석 (Linear Regression) 파라미터 설정")
        c1, c2, c3 = st.columns(3)
        fit_intercept_lr = c1.selectbox("Fit Intercept (절편 계산)", [True, False], index=0)
        positive_lr = c2.selectbox("Positive (회귀계수 양수 제약)", [False, True], index=0)
        scale_lr = c3.selectbox("Feature Scaling (표준화)", [True, False], index=0)

        if st.button("🚀 Linear Regression 모델 학습", type="primary"):
            scaler = StandardScaler() if scale_lr else None
            X_tr = scaler.fit_transform(X_train) if scaler else X_train
            X_te = scaler.transform(X_test) if scaler else X_test
            model = LinearRegression(fit_intercept=fit_intercept_lr, positive=positive_lr)
            model.fit(X_tr, y_train)
            tr_pred, te_pred = model.predict(X_tr), model.predict(X_te)

            st.session_state.model_train_results["Linear Regression"] = calculate_regression_metrics(y_train, tr_pred)
            st.session_state.model_results["Linear Regression"] = calculate_regression_metrics(y_test, te_pred)
            st.session_state.model_predictions["Linear Regression"] = pd.DataFrame({
                "실제 연봉(USD)": np.round(y_test.values, 2),
                "예측 연봉(USD)": np.round(te_pred, 2),
                "오차(실제-예측)": np.round(y_test.values - te_pred, 2)
            })
            st.session_state.model_importances["Linear Regression"] = pd.DataFrame({
                "변수명": X_train.columns,
                "중요도": np.abs(model.coef_)
            }).sort_values("중요도", ascending=False).head(15)
            st.session_state.trained_models["Linear Regression"] = model
            st.session_state.trained_scalers["Linear Regression"] = scaler

        if "Linear Regression" in st.session_state.model_results:
            st.success("✅ Linear Regression 학습 결과")
            comp_df = pd.DataFrame(
                [st.session_state.model_train_results["Linear Regression"], st.session_state.model_results["Linear Regression"]],
                index=["학습용 데이터셋 (Training dataset)", "검증용 데이터셋 (Validation dataset)"]
            )
            st.dataframe(comp_df, use_container_width=True)
            imp_df = st.session_state.model_importances["Linear Regression"]
            st.plotly_chart(px.bar(imp_df, x="중요도", y="변수명", orientation="h", title="변수별 중요도 (회귀계수 절댓값 기준 상위 15개)"), use_container_width=True)

    # 2. 의사결정 나무
    elif st.session_state.active_model_tab == "Decision Tree":
        st.subheader("🌳 의사결정 나무 (Decision Tree Regressor) 파라미터 설정")
        st.caption("※ 참고: 연속형 연봉 예측(회귀 트리)에서는 분류용 지니 계수(Gini Index) 대신 **분산 감소(Variance Reduction / MSE)**를 불순도 지표로 사용합니다.")
        criterion_label = st.selectbox(
            "분할 기준 (Criterion)",
            [
                "분산 감소 (Variance Reduction / MSE) — squared_error",
                "개선된 분산 감소 (Friedman MSE, 지니 기반 회귀 대응) — friedman_mse"
            ]
        )
        criterion_dt = "squared_error" if "squared_error" in criterion_label else "friedman_mse"

        c1, c2 = st.columns(2)
        with c1:
            use_depth = st.checkbox("Max Depth 설정 (체크 해제 시 None)", value=True)
            max_depth_dt = st.slider("Max Depth (트리 최대 깊이)", 1, 30, 5) if use_depth else None
            use_split = st.checkbox("Min Samples Split 설정 (체크 해제 시 None→기본 2)", value=True)
            min_split_dt = st.slider("Min Samples Split (분할 최소 샘플 수)", 2, 50, 5) if use_split else 2
        with c2:
            use_leaf = st.checkbox("Min Samples Leaf 설정 (체크 해제 시 None→기본 1)", value=True)
            min_leaf_dt = st.slider("Min Samples Leaf (말단 노드 최소 샘플 수)", 1, 30, 2) if use_leaf else 1
            use_max_leaf = st.checkbox("Max Leaf Nodes 설정 (체크 해제 시 None)", value=False)
            max_leaf_dt = st.slider("Max Leaf Nodes (최대 말단 노드 수)", 2, 50, 15) if use_max_leaf else None

        if st.button("🚀 Decision Tree 모델 학습", type="primary"):
            model = DecisionTreeRegressor(
                criterion=criterion_dt,
                max_depth=max_depth_dt,
                min_samples_split=min_split_dt,
                min_samples_leaf=min_leaf_dt,
                max_leaf_nodes=max_leaf_dt,
                random_state=42
            )
            model.fit(X_train, y_train)
            tr_pred, te_pred = model.predict(X_train), model.predict(X_test)
            st.session_state.model_train_results["Decision Tree"] = calculate_regression_metrics(y_train, tr_pred)
            st.session_state.model_results["Decision Tree"] = calculate_regression_metrics(y_test, te_pred)
            st.session_state.model_predictions["Decision Tree"] = pd.DataFrame({
                "실제 연봉(USD)": np.round(y_test.values, 2),
                "예측 연봉(USD)": np.round(te_pred, 2),
                "오차(실제-예측)": np.round(y_test.values - te_pred, 2)
            })
            st.session_state.model_importances["Decision Tree"] = pd.DataFrame({
                "변수명": X_train.columns,
                "중요도": model.feature_importances_
            }).sort_values("중요도", ascending=False).head(15)
            st.session_state.trained_models["Decision Tree"] = model
            st.session_state.trained_scalers["Decision Tree"] = None

        if "Decision Tree" in st.session_state.model_results:
            st.success("✅ Decision Tree 학습 결과")
            comp_df = pd.DataFrame(
                [st.session_state.model_train_results["Decision Tree"], st.session_state.model_results["Decision Tree"]],
                index=["학습용 데이터셋 (Training dataset)", "검증용 데이터셋 (Validation dataset)"]
            )
            st.dataframe(comp_df, use_container_width=True)
            imp_df = st.session_state.model_importances["Decision Tree"]
            st.plotly_chart(px.bar(imp_df, x="중요도", y="변수명", orientation="h", title="변수별 중요도 (Feature Importance 상위 15개)"), use_container_width=True)

            st.markdown("##### 🌳 의사결정 나무 모형 시각화 & PDF 다운로드")
            fig_tree, ax_tree = plt.subplots(figsize=(16, 8))
            plot_tree(
                st.session_state.trained_models["Decision Tree"],
                feature_names=X_train.columns.tolist(),
                filled=True, rounded=True, max_depth=3, fontsize=8, ax=ax_tree
            )
            ax_tree.set_title("Decision Tree Structure (Top 3 Levels Shown)")
            st.pyplot(fig_tree)
            pdf_tree = io.BytesIO()
            fig_tree.savefig(pdf_tree, format="pdf", bbox_inches="tight")
            pdf_tree.seek(0)
            st.download_button("📥 트리 모형 PDF 다운로드", data=pdf_tree, file_name="decision_tree_model.pdf", mime="application/pdf")
            plt.close(fig_tree)

    # 3. 인공신경망 (DNN / MLP)
    elif st.session_state.active_model_tab == "DNN (MLP)":
        st.subheader("🧠 인공신경망 (ANN / DNN) 파라미터 설정")
        c1, c2 = st.columns(2)
        with c1:
            hidden_input = st.text_input(
                "은닉층 구조 직접 입력 (쉼표로 구분, 예: 100, 50 또는 32, 16)",
                value="64, 32"
            )
            alpha_nn = st.slider("Alpha 값 (L2 규제 강도)", 0.0001, 0.1, 0.001, 0.0005, format="%.4f")
            lr_init_nn = st.slider("Learning Rate Init (초기 학습률)", 0.0001, 0.05, 0.001, 0.0005, format="%.4f")
        with c2:
            max_iter_nn = st.slider("Max Iter (최대 학습 에포크)", 100, 1500, 300, 50)
            act_map = {
                "relu — 0 이하를 0으로 만들어 기울기 소실 완화(회귀·딥러닝 표준)": "relu",
                "tanh — -1~1 대칭 S자 곡선(0 중심 분포 유리)": "tanh",
                "logistic — 0~1 S자 시그모이드 함수": "logistic"
            }
            act_label = st.selectbox("Activation (활성화 함수)", list(act_map.keys()))
            activation_nn = act_map[act_label]
            batch_size_str = st.selectbox("Batch Size (배치 크기)", ["auto", "32", "64", "128", "256"], index=1)

        try:
            hidden_layers = tuple(int(x.strip()) for x in hidden_input.split(",") if x.strip())
            if not hidden_layers or any(v <= 0 for v in hidden_layers):
                raise ValueError
        except ValueError:
            st.error("은닉층 구조는 양의 정수를 쉼표로 구분해 입력해 주세요 (예: `64, 32`).")
            st.stop()

        batch_size = "auto" if batch_size_str == "auto" else int(batch_size_str)

        if st.button("🚀 DNN (MLP) 모델 학습", type="primary"):
            with st.spinner("신경망 모델 학습 및 변수 중요도 계산 중..."):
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
                tr_pred, te_pred = model.predict(X_tr_scaled), model.predict(X_te_scaled)
                st.session_state.model_train_results["DNN (MLP)"] = calculate_regression_metrics(y_train, tr_pred)
                st.session_state.model_results["DNN (MLP)"] = calculate_regression_metrics(y_test, te_pred)
                st.session_state.model_predictions["DNN (MLP)"] = pd.DataFrame({
                    "실제 연봉(USD)": np.round(y_test.values, 2),
                    "예측 연봉(USD)": np.round(te_pred, 2),
                    "오차(실제-예측)": np.round(y_test.values - te_pred, 2)
                })
                perm = permutation_importance(model, X_te_scaled, y_test, n_repeats=5, random_state=42)
                st.session_state.model_importances["DNN (MLP)"] = pd.DataFrame({
                    "변수명": X_train.columns,
                    "중요도": np.maximum(perm.importances_mean, 0)
                }).sort_values("중요도", ascending=False).head(15)
                st.session_state.trained_models["DNN (MLP)"] = model
                st.session_state.trained_scalers["DNN (MLP)"] = scaler

        if "DNN (MLP)" in st.session_state.model_results:
            st.success("✅ DNN (MLP) 학습 결과")
            comp_df = pd.DataFrame(
                [st.session_state.model_train_results["DNN (MLP)"], st.session_state.model_results["DNN (MLP)"]],
                index=["학습용 데이터셋 (Training dataset)", "검증용 데이터셋 (Validation dataset)"]
            )
            st.dataframe(comp_df, use_container_width=True)
            imp_df = st.session_state.model_importances["DNN (MLP)"]
            st.plotly_chart(px.bar(imp_df, x="중요도", y="변수명", orientation="h", title="변수별 중요도 (Permutation Importance 상위 15개)"), use_container_width=True)

            st.markdown("##### 🧠 신경망 구조도 시각화 & PDF 다운로드")
            layer_sizes = [X_train.shape[1]] + list(hidden_layers) + [1]
            fig_nn = draw_nn_architecture_pdf(layer_sizes, activation_nn)
            st.pyplot(fig_nn)
            pdf_nn = io.BytesIO()
            fig_nn.savefig(pdf_nn, format="pdf", bbox_inches="tight")
            pdf_nn.seek(0)
            st.download_button("📥 신경망 모형 PDF 다운로드", data=pdf_nn, file_name="neural_network_model.pdf", mime="application/pdf")
            plt.close(fig_nn)

# ---------------------------------------------------------
# 페이지 7: 결과 분석 (ANOVA + 보고서 미리보기 & PDF 출력)
# ---------------------------------------------------------
elif menu == "7. 결과 분석":
    st.title("📊 모델 성능 비교 및 결과 분석")
    if not st.session_state.model_results:
        st.warning("⚠️ 먼저 '6. 모델 학습'에서 최소 1개 이상의 모델을 학습시켜 주세요.")
        st.stop()

    st.subheader("1️⃣ 모델 간 성능 지표 비교표 (검증용 데이터셋 기준)")
    results_df = pd.DataFrame.from_dict(st.session_state.model_results, orient="index")
    results_df.index.name = "모델명"
    results_df_reset = results_df.reset_index()
    st.dataframe(results_df_reset, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(px.bar(results_df_reset.melt(id_vars="모델명", value_vars=["ME", "RMSE", "MAE"], var_name="평가지표", value_name="오차값(USD)"), x="모델명", y="오차값(USD)", color="평가지표", barmode="group", title="금액 기준 오차 지표"), use_container_width=True)
    with c2:
        st.plotly_chart(px.bar(results_df_reset.melt(id_vars="모델명", value_vars=["MPE (%)", "MAPE (%)"], var_name="평가지표", value_name="오차율(%)"), x="모델명", y="오차율(%)", color="평가지표", barmode="group", title="비율 기준 오차 지표"), use_container_width=True)

    st.markdown("---")
    st.subheader("2️⃣ 모델 간 성능 차이 유의성 검증 (ANOVA 일원분산분석)")
    model_names = list(st.session_state.model_predictions.keys())
    if len(model_names) >= 2:
        abs_errors = [np.abs(st.session_state.model_predictions[m]["오차(실제-예측)"].values) for m in model_names]
        f_stat, p_val = stats.f_oneway(*abs_errors)
        is_sig = "통계적으로 유의미함 (p < 0.05)" if p_val < 0.05 else "통계적으로 유의미하지 않음 (p ≥ 0.05)"
        anova_df = pd.DataFrame([{
            "비교 모델 수": len(model_names),
            "비교 대상": ", ".join(model_names),
            "F-통계량": round(float(f_stat), 4),
            "p-value": round(float(p_val), 6),
            "검정 결과 (α=0.05)": is_sig
        }])
        st.dataframe(anova_df, use_container_width=True, hide_index=True)
    else:
        st.info("ANOVA 검증을 위해 '6. 모델 학습'에서 최소 2개 이상의 모델을 학습시켜 주세요.")

    st.markdown("---")
    st.subheader("3️⃣ 모델별 상세 예측 결과")
    sel_m = st.selectbox("확인할 모델 선택", model_names)
    st.dataframe(st.session_state.model_predictions[sel_m], use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("4️⃣ 실무 활용용 모델 분석 보고서 (미리보기 & PDF 출력)")
    best_model_row = results_df_reset.loc[results_df_reset["RMSE"].idxmin()]
    best_name = best_model_row["모델명"]

    report_lines = [
        "# AI 직무 연봉 예측 모델 분석 보고서",
        f"- 분석 데이터: {st.session_state.file_name}",
        f"- 학습용 데이터셋: {len(st.session_state.X_train):,}행 / 검증용 데이터셋: {len(st.session_state.X_test):,}행",
        f"- 종속변수(Y): {st.session_state.target_col}",
        "## 1. 최우수 성능 모델 요약 (RMSE 기준)",
        f"- 추천 모델: {best_name}",
        f"- RMSE: {best_model_row['RMSE']:,.2f} USD | MAE: {best_model_row['MAE']:,.2f} USD | MAPE: {best_model_row['MAPE (%)']:.2f}%",
        "## 2. 모델별 검증 성능 비교"
    ]
    for _, r in results_df_reset.iterrows():
        report_lines.append(f"- {r['모델명']}: RMSE={r['RMSE']:,.2f}, MAE={r['MAE']:,.2f}, MAPE={r['MAPE (%)']:.2f}%, ME={r['ME']:,.2f}")

    if len(model_names) >= 2:
        report_lines.append("## 3. ANOVA 통계 검증 결과")
        report_lines.append(f"- F-statistic={f_stat:.4f}, p-value={p_val:.6f} ({is_sig})")

    report_lines.append("## 4. 주요 인사이트 및 활용 제안")
    report_lines.append("- 데이터 분할 선행 및 변수별 이상치 2단계 정제를 통해 데이터 누수와 과적합을 최소화함.")
    report_lines.append("- 최종 채택 모델의 변수 중요도를 기반으로 채용/보상 전략 및 커리어 목표 설정에 활용 가능.")

    with st.expander("📄 보고서 미리보기 (Review)", expanded=True):
        st.markdown("\n\n".join(report_lines))

    pdf_report = generate_report_pdf_bytes(report_lines)
    st.download_button("📥 분석 보고서 PDF 다운로드", data=pdf_report, file_name="ai_salary_analysis_report.pdf", mime="application/pdf", type="primary")

    csv_data = results_df_reset.to_csv(index=False).encode("utf-8-sig")
    st.download_button("📥 모델 성능 비교표 CSV 다운로드", data=csv_data, file_name="ai_salary_model_comparison.csv", mime="text/csv")
