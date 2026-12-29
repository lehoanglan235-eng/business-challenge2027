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
        "ai_salary_premium_pct": np
