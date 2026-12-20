from __future__ import annotations

import csv
import time
import textwrap

import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# SYNTHORA AI - SYNTHETIC DATA INTELLIGENCE PLATFORM
# ============================================================

st.set_page_config(
    page_title="SYNTHORA AI | Synthetic Data Intelligence",
    page_icon="S",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# SESSION STATE
# ============================================================

DEFAULTS = {
    "raw_df": None,
    "file_name": None,
    "profile": None,
    "synthetic_df": None,
    "evaluation": None,
    "generation_count": 1000,
    "nav_radio": "Home",
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# HTML RENDERING FIX
# ============================================================

def render_markdown(content, **kwargs):
    """
    Render HTML with st.html and ordinary Markdown with st.markdown.
    """
    if isinstance(content, str):
        content = textwrap.dedent(content).strip("\n")

    if kwargs.get("unsafe_allow_html", False):
        return st.html(content)

    return st.markdown(content, **kwargs)



# ============================================================
# DESIGN SYSTEMdef render_markdown
# ============================================================

render_markdown(
    """
<style>

@import url(
'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap'
);

:root {
    --bg: #07110e;
    --panel: #0d1b16;
    --green: #75d6a0;
    --muted: #91a69a;
    --white: #eef7f0;
    --line: rgba(159,205,177,.13);
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(
            ellipse at 82% 0%,
            rgba(35,112,72,.16),
            transparent 36%
        ),
        linear-gradient(
            180deg,
            #07110e 0%,
            #08130f 100%
        );
    color: var(--white);
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #091610;
    border-right: 1px solid var(--line);
}

[data-testid="stSidebar"] * {
    color: #dcebe1;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 4rem;
    max-width: 1440px;
}

h1, h2, h3, h4 {
    font-family: 'Manrope', sans-serif !important;
    letter-spacing: -.035em;
    color: #f0f8f2 !important;
}

p, li, label {
    color: #c1d2c7;
}

.brand {
    font-family: 'Manrope', sans-serif;
    font-size: 1.15rem;
    font-weight: 800;
    letter-spacing: .12em;
    color: #f1fff5;
}

.brand span {
    color: var(--green);
}

.eyebrow {
    color: var(--green);
    text-transform: uppercase;
    letter-spacing: .19em;
    font-size: .70rem;
    font-weight: 700;
}

.hero-title {
    font-family: 'Manrope', sans-serif;
    font-size: clamp(2.6rem, 5vw, 4.8rem);
    line-height: 1.04;
    letter-spacing: -.065em;
    font-weight: 800;
    color: #f2faf4;
    margin: .7rem 0 1rem 0;
}

.hero-title span {
    color: #83dba7;
}

.hero-copy {
    color: #a9beb1;
    font-size: 1.05rem;
    line-height: 1.8;
    max-width: 760px;
}

.panel {
    background: linear-gradient(
        145deg,
        rgba(17,39,29,.96),
        rgba(11,26,19,.96)
    );
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 1.25rem 1.35rem;
    height: 100%;
}

.panel-label {
    color: #8fa99a;
    font-size: .72rem;
    letter-spacing: .13em;
    text-transform: uppercase;
    font-weight: 700;
}

.panel-title {
    color: #f0f8f2;
    font-family: 'Manrope', sans-serif;
    font-weight: 700;
    font-size: 1.08rem;
    margin: .45rem 0;
}

.panel-copy {
    color: #9fb5a6;
    font-size: .9rem;
    line-height: 1.65;
}

.step-number {
    color: #77d9a1;
    font-family: 'Manrope', sans-serif;
    font-size: 1.55rem;
    font-weight: 800;
}

.section-kicker {
    color: #82dca7;
    font-size: .72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: .16em;
}

.section-heading {
    color: #eff8f1;
    font-family: 'Manrope', sans-serif;
    font-size: 1.8rem;
    font-weight: 800;
    letter-spacing: -.045em;
    margin: .3rem 0 .45rem 0;
}

.muted {
    color: #91a99a;
}

/* PRIMARY AND DOWNLOAD BUTTONS */
.stButton > button,
.stDownloadButton > button {
    background: #83dba7 !important;
    color: #07130d !important;
    border: 1px solid #83dba7 !important;
    border-radius: 10px !important;
    padding: .62rem 1.1rem !important;
    font-weight: 800 !important;
    font-size: 0.95rem !important;
    min-height: 2.8rem;
    transition: all .2s ease;
}

/* FORCE BUTTON TEXT COLOUR */
.stButton > button p,
.stDownloadButton > button p,
.stButton > button span,
.stDownloadButton > button span {
    color: #07130d !important;
    font-weight: 800 !important;
}

/* HOVER */
.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #a2eabb !important;
    border-color: #a2eabb !important;
    color: #06110b !important;
}

/* FOCUS */
.stButton > button:focus,
.stDownloadButton > button:focus {
    color: #07130d !important;
    border-color: #b4f3ca !important;
    box-shadow: 0 0 0 2px rgba(131,219,167,.25) !important;
}

/* DISABLED */
.stButton > button:disabled,
.stDownloadButton > button:disabled {
    background: #345443 !important;
    color: #c1d2c7 !important;
    border-color: #345443 !important;
    opacity: .75;
}


.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"],
.stFileUploader section {
    background: #102219 !important;
    color: #eaf5ed !important;
    border-color: rgba(159,205,177,.2) !important;
}

[data-testid="stMetric"] {
    background: #0e2018;
    border: 1px solid var(--line);
    padding: 1rem;
    border-radius: 14px;
}

[data-testid="stMetricLabel"] {
    color: #9db4a4 !important;
}

[data-testid="stMetricValue"] {
    color: #e9f7ed !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--line);
    border-radius: 12px;
}

hr {
    border-color: var(--line);
}

.notice {
    background: rgba(117,214,160,.08);
    border: 1px solid rgba(117,214,160,.22);
    border-radius: 12px;
    padding: .9rem 1rem;
    color: #c8e8d3;
    line-height: 1.6;
}

.warning {
    background: rgba(224,174,93,.08);
    border: 1px solid rgba(224,174,93,.22);
    border-radius: 12px;
    padding: .9rem 1rem;
    color: #e8d7b7;
    line-height: 1.6;
}

</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# CSV READER
# ============================================================

def read_uploaded_csv(uploaded_file):

    raw = uploaded_file.getvalue()

    sample = raw[:65536].decode(
        "utf-8-sig",
        errors="replace"
    )

    try:
        dialect = csv.Sniffer().sniff(
            sample,
            delimiters=",;\t|"
        )

        delimiter = dialect.delimiter

    except csv.Error:
        delimiter = ","

    uploaded_file.seek(0)

    try:
        return pd.read_csv(
            uploaded_file,
            sep=delimiter,
            low_memory=False
        )

    except Exception:
        uploaded_file.seek(0)

        return pd.read_csv(
            uploaded_file,
            sep=None,
            engine="python"
        )


# ============================================================
# DATASET PROFILING
# ============================================================

def dataframe_profile(df):

    numeric_cols = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_cols = [
        col for col in df.columns
        if col not in numeric_cols
    ]

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "numeric": numeric_cols,
        "categorical": categorical_cols,
        "missing": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "memory_mb": round(
            df.memory_usage(deep=True).sum() / (1024 ** 2),
            2
        )
    }


# ============================================================
# SYNTHETIC DATA GENERATION
# ============================================================

def run_synthetic_generation(df, row_count):

    try:
        from sdv.metadata import Metadata

        from sdv.single_table import (
            GaussianCopulaSynthesizer
        )

    except ImportError as exc:

        raise RuntimeError(
            "SDV is not installed. Run: "
            ".\\.venv\\Scripts\\python.exe -m pip install sdv"
        ) from exc

    table_name = "uploaded_data"

    metadata = Metadata.detect_from_dataframes(
        data={table_name: df}
    )

    synthesizer = GaussianCopulaSynthesizer(
        metadata
    )

    synthesizer.fit(
        data={table_name: df}
    )

    sampled = synthesizer.sample(
        num_rows=int(row_count)
    )

    if isinstance(sampled, dict):
        sampled = sampled[table_name]

    return sampled


# ============================================================
# SIMILARITY ANALYSIS
# ============================================================

def compare_distributions(original, synthetic):

    from scipy.stats import ks_2samp

    numeric_cols = original.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_cols = [
        col for col in original.columns
        if col not in numeric_cols
    ]

    numeric_results = []
    categorical_results = []

    for col in numeric_cols:

        a = pd.to_numeric(
            original[col],
            errors="coerce"
        ).dropna()

        b = pd.to_numeric(
            synthetic[col],
            errors="coerce"
        ).dropna()

        if len(a) and len(b):

            ks = float(
                ks_2samp(a, b).statistic
            )

            numeric_results.append({
                "Feature": col,
                "KS statistic": round(ks, 4),
                "Distribution similarity (%)": round(
                    (1 - ks) * 100,
                    2
                )
            })

    for col in categorical_cols:

        a = original[col].astype(
            "string"
        ).fillna("<MISSING>").value_counts(
            normalize=True
        )

        b = synthetic[col].astype(
            "string"
        ).fillna("<MISSING>").value_counts(
            normalize=True
        )

        categories = a.index.union(b.index)

        tvd = float(
            (
                a.reindex(categories, fill_value=0)
                -
                b.reindex(categories, fill_value=0)
            ).abs().sum() / 2
        )

        categorical_results.append({
            "Feature": col,
            "TVD": round(tvd, 4),
            "Distribution similarity (%)": round(
                (1 - tvd) * 100,
                2
            )
        })

    return (
        pd.DataFrame(numeric_results),
        pd.DataFrame(categorical_results)
    )


# ============================================================
# PRELIMINARY PRIVACY SCREENING
# ============================================================

def privacy_screen(original, synthetic):

    from sklearn.preprocessing import StandardScaler

    from sklearn.neighbors import NearestNeighbors

    numeric_cols = original.select_dtypes(
        include=np.number
    ).columns.tolist()

    if not numeric_cols:

        return {
            "available": False,
            "reason": "No numerical columns available."
        }

    original_num = original[numeric_cols].replace(
        [np.inf, -np.inf],
        np.nan
    )

    synthetic_num = synthetic[numeric_cols].replace(
        [np.inf, -np.inf],
        np.nan
    )

    medians = original_num.median().fillna(0)

    original_num = original_num.fillna(medians)

    synthetic_num = synthetic_num.fillna(medians)

    scaler = StandardScaler()

    original_scaled = scaler.fit_transform(
        original_num
    )

    synthetic_scaled = scaler.transform(
        synthetic_num
    )

    if len(original_scaled) < 2:

        return {
            "available": False,
            "reason": "At least two original rows are required."
        }

    baseline_model = NearestNeighbors(
        n_neighbors=2
    )

    baseline_model.fit(original_scaled)

    baseline_distances, _ = baseline_model.kneighbors(
        original_scaled
    )

    baseline_nearest = baseline_distances[:, 1]

    cross_model = NearestNeighbors(
        n_neighbors=1
    )

    cross_model.fit(original_scaled)

    synthetic_distances, _ = cross_model.kneighbors(
        synthetic_scaled
    )

    synthetic_nearest = synthetic_distances[:, 0]

    threshold = float(
        np.percentile(baseline_nearest, 5)
    )

    flagged = int(
        np.sum(synthetic_nearest <= threshold)
    )

    return {
        "available": True,
        "baseline_mean": float(
            np.mean(baseline_nearest)
        ),
        "synthetic_mean": float(
            np.mean(synthetic_nearest)
        ),
        "threshold": threshold,
        "flagged": flagged,
        "flagged_pct": (
            flagged / max(len(synthetic_nearest), 1)
        ) * 100,
        "features_used": numeric_cols
    }


# ============================================================
# EXPORT FUNCTION
# ============================================================

def to_csv_bytes(df):

    return df.to_csv(
        index=False
    ).encode("utf-8-sig")


# ============================================================
# NAVIGATION
# ============================================================

def set_page(page):
    st.session_state.pending_page = page


if "pending_page" in st.session_state:
    st.session_state.nav_radio = st.session_state.pop("pending_page")


with st.sidebar:

    render_markdown(
        '<div class="brand">SYNTHORA<span> AI</span></div>',
        unsafe_allow_html=True
    )

    st.caption(
        "ASIE · Adaptive Synthetic Intelligence Engine"
    )

    render_markdown("---")

    page = st.radio(
        "WORKSPACE",
        [
            "Home",
            "Dataset Workspace",
            "Evaluation",
            "Export Center"
        ],
        key="nav_radio"
    )

    render_markdown("---")

    if st.session_state.raw_df is not None:

        render_markdown("**CURRENT DATASET**")

        st.caption(
            st.session_state.file_name
        )

        st.caption(
            f"{len(st.session_state.raw_df):,} rows · "
            f"{len(st.session_state.raw_df.columns):,} columns"
        )

    else:

        st.caption("No dataset uploaded yet.")

    render_markdown("---")

    st.caption(
        "Generate Intelligence. Preserve Privacy."
    )

    st.caption(
        "Prototype · Single-table CSV workflow"
    )


# ============================================================
# HOME PAGE
# ============================================================

if page == "Home":

    render_markdown(
        '<div class="eyebrow">ADAPTIVE SYNTHETIC INTELLIGENCE ENGINE</div>',
        unsafe_allow_html=True
    )

    render_markdown(
        '<div class="hero-title">Your data stays yours.<br><span>New data starts here.</span></div>',
        unsafe_allow_html=True
    )

    render_markdown(
        """
        <div class="hero-copy">
        SYNTHORA AI transforms an uploaded structured dataset
        into newly generated synthetic records.

        It analyses the dataset, learns statistical patterns,
        generates artificial data, and provides quality and
        preliminary privacy assessments.

        This helps teams explore and develop with data while
        reducing the need to distribute original records.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    render_markdown(
        """
        <div class="notice">
        <b>What is synthetic data?</b><br>

        Synthetic data is artificially generated data created
        by learning patterns from an existing dataset.

        It is not simply a copy of the original rows and it is
        not the same as replacing names with fake names.

        A generation model learns statistical characteristics
        and uses them to create new records.

        Synthetic data can still carry privacy risks,
        so it must be evaluated.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    render_markdown(
        '<div class="section-kicker">UNDERSTAND THE USE CASE</div>',
        unsafe_allow_html=True
    )

    render_markdown(
        '<div class="section-heading">From sensitive records to research-ready synthetic data</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(
        [1, 1],
        gap="large"
    )

    with left:

        render_markdown(
            """
            <div class="panel">

                <div class="panel-label">
                    REAL-WORLD EXAMPLE · HEALTHCARE
                </div>

                <div class="panel-title">
                    A hospital wants to support external research
                </div>

                <div class="panel-copy">

                    A hospital holds patient records containing
                    age, diagnosis, treatment history and other
                    sensitive information.

                    An external research team wants data to test
                    an analysis pipeline or develop an early
                    machine learning prototype.

                    Sharing identifiable patient records may
                    create privacy, legal and governance concerns.

                    <br><br>

                    With appropriate governance, the hospital can
                    explore generating synthetic records from an
                    authorised dataset instead of directly
                    distributing the original records.

                </div>

            </div>
            """,
            unsafe_allow_html=True
        )

    with right:

        render_markdown(
            """
            <div class="panel">

                <div class="panel-label">
                    HOW SYNTHORA HELPS
                </div>

                <div class="panel-title">
                    A controlled generation workflow
                </div>

                <div class="panel-copy">

                    SYNTHORA analyses the authorised source dataset,
                    fits a synthetic data model, and creates new
                    artificial records.

                    The research team can use those records for
                    exploratory analysis, software testing and
                    initial model development.

                    <br><br>

                    The generated data must still be assessed for
                    usefulness and privacy risk.

                    Any model intended for real clinical use must
                    be validated using appropriate real-world
                    clinical evidence.

                </div>

            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")

    render_markdown(
        '<div class="section-kicker">THE SYNTHORA WORKFLOW</div>',
        unsafe_allow_html=True
    )

    render_markdown(
        '<div class="section-heading">One guided process. From upload to export.</div>',
        unsafe_allow_html=True
    )

    workflow = st.columns(4)

    steps = [
        (
            "01",
            "Analyse",
            "Understand structure, column types, missing values and data patterns."
        ),
        (
            "02",
            "Configure",
            "Choose a generation size and review the generation approach."
        ),
        (
            "03",
            "Generate",
            "Fit the model and create new synthetic records."
        ),
        (
            "04",
            "Evaluate",
            "Review distribution similarity and preliminary privacy screening."
        )
    ]

    for col, (number, title, description) in zip(
        workflow,
        steps
    ):

        with col:

            render_markdown(
                f"""
                <div class="panel">

                    <div class="step-number">
                        {number}
                    </div>

                    <div class="panel-title">
                        {title}
                    </div>

                    <div class="panel-copy">
                        {description}
                    </div>

                </div>
                """,
                unsafe_allow_html=True
            )

    st.write("")

    render_markdown("---")

    render_markdown(
        '<div class="section-kicker">GET STARTED</div>',
        unsafe_allow_html=True
    )

    render_markdown(
        '<div class="section-heading">Upload your dataset</div>',
        unsafe_allow_html=True
    )

    render_markdown(
        """
        <p class="muted">
        Start with a structured CSV file.
        Upload only datasets you are authorised to process.
        </p>
        """,
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV dataset",
        type=["csv"],
        help="First release supports single-table CSV datasets.",
        key="home_csv_upload"
    )

    if uploaded_file is not None:

        try:

            candidate_df = read_uploaded_csv(
                uploaded_file
            )

            if candidate_df.empty:

                st.error(
                    "The uploaded CSV does not contain usable data."
                )

            else:

                st.success(
                    f"File ready: {uploaded_file.name} · "
                    f"{len(candidate_df):,} rows · "
                    f"{len(candidate_df.columns):,} columns"
                )

                st.dataframe(
                    candidate_df.head(5),
                    use_container_width=True
                )

                if st.button(
                    "Continue to dataset analysis",
                    type="primary",
                    use_container_width=True
                ):

                    st.session_state.raw_df = candidate_df

                    st.session_state.file_name = uploaded_file.name

                    st.session_state.profile = None

                    st.session_state.synthetic_df = None

                    st.session_state.evaluation = None

                    set_page("Dataset Workspace")

                    st.rerun()

        except Exception as exc:

            st.error(
                f"Could not read this CSV file: {exc}"
            )

    st.write("")

    render_markdown(
        """
        <div class="warning">

        <b>Scope and responsible use</b><br>

        This prototype supports single-table CSV data.

        Synthetic generation does not guarantee anonymity,
        eliminate privacy risk, or establish clinical validity.

        Use only datasets you are authorised to process.

        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# DATASET WORKSPACE
# ============================================================

elif page == "Dataset Workspace":

    render_markdown(
        '<div class="eyebrow">WORKSPACE / DATA PIPELINE</div>',
        unsafe_allow_html=True
    )

    render_markdown(
        '<div class="section-heading">Dataset intelligence & generation</div>',
        unsafe_allow_html=True
    )

    if st.session_state.raw_df is None:

        st.info(
            "No dataset uploaded. Return to Home and upload a CSV file."
        )

        if st.button("Go to Home"):

            set_page("Home")

            st.rerun()

    else:

        df = st.session_state.raw_df

        render_markdown(
            f"""
            <div class="notice">
                <b>{st.session_state.file_name}</b> ·
                {len(df):,} records ·
                {len(df.columns):,} features
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("")

        render_markdown(
            "### Stage 1 · Dataset analysis"
        )

        st.write(
            "Run the analysis to inspect the uploaded dataset before generation."
        )

        if st.button(
            "Run dataset analysis",
            type="primary"
        ):

            with st.spinner(
                "Analysing dataset structure and quality..."
            ):

                st.session_state.profile = dataframe_profile(df)

                time.sleep(0.4)

            st.success(
                "Dataset analysis completed."
            )

        if st.session_state.profile is not None:

            p = st.session_state.profile

            m1, m2, m3, m4 = st.columns(4)

            m1.metric(
                "Records",
                f"{p['rows']:,}"
            )

            m2.metric(
                "Features",
                f"{p['columns']:,}"
            )

            m3.metric(
                "Missing values",
                f"{p['missing']:,}"
            )

            m4.metric(
                "Duplicate rows",
                f"{p['duplicates']:,}"
            )

            tab1, tab2, tab3 = st.tabs(
                [
                    "Column profile",
                    "Numerical summary",
                    "Data preview"
                ]
            )

            with tab1:

                profile_table = pd.DataFrame({

                    "Feature": df.columns,

                    "Data type": [
                        str(df[c].dtype)
                        for c in df.columns
                    ],

                    "Missing": [
                        int(df[c].isna().sum())
                        for c in df.columns
                    ],

                    "Unique values": [
                        int(df[c].nunique(dropna=True))
                        for c in df.columns
                    ],

                    "Role": [
                        "Numerical"
                        if c in p["numeric"]
                        else "Categorical"
                        for c in df.columns
                    ]

                })

                st.dataframe(
                    profile_table,
                    use_container_width=True,
                    hide_index=True
                )

            with tab2:

                if p["numeric"]:

                    st.dataframe(
                        df[p["numeric"]].describe().T,
                        use_container_width=True
                    )

                else:

                    st.info(
                        "No numerical columns detected."
                    )

            with tab3:

                st.dataframe(
                    df.head(30),
                    use_container_width=True
                )

            render_markdown("---")

            render_markdown(
                "### Stage 2 · Generation configuration"
            )

            st.write(
                "Choose how many new synthetic records you want SYNTHORA to generate."
            )

            c1, c2 = st.columns(2)

            with c1:

                generation_count = st.number_input(
                    "Number of synthetic records",
                    min_value=100,
                    max_value=100000,
                    value=int(
                        st.session_state.generation_count
                    ),
                    step=100
                )

                st.session_state.generation_count = int(
                    generation_count
                )

            with c2:

                render_markdown(
                    """
                    <div class="panel">

                        <div class="panel-label">
                            CURRENT GENERATION METHOD
                        </div>

                        <div class="panel-title">
                            Gaussian Copula
                        </div>

                        <div class="panel-copy">

                            A statistical synthetic data model
                            that learns distributions and
                            relationships in tabular data.

                            This is the currently supported
                            baseline generator.

                        </div>

                    </div>
                    """,
                    unsafe_allow_html=True
                )

            render_markdown(
                """
                <div class="warning">

                Generation time depends on dataset size,
                column complexity and available memory.

                The first release uses Gaussian Copula.
                Automatic benchmarking of multiple models
                is not implemented yet.

                </div>
                """,
                unsafe_allow_html=True
            )

            if st.button(
                "Generate synthetic dataset",
                type="primary",
                use_container_width=True
            ):

                try:

                    progress = st.progress(
                        0,
                        text="Preparing generation..."
                    )

                    progress.progress(
                        15,
                        text="Detecting table metadata..."
                    )

                    progress.progress(
                        35,
                        text="Fitting Gaussian Copula model..."
                    )

                    synthetic = run_synthetic_generation(
                        df,
                        int(generation_count)
                    )

                    progress.progress(
                        90,
                        text="Preparing generated records..."
                    )

                    st.session_state.synthetic_df = synthetic

                    st.session_state.evaluation = None

                    progress.progress(
                        100,
                        text="Synthetic data generated."
                    )

                    st.success(
                        f"Generation complete: "
                        f"{len(synthetic):,} synthetic records created."
                    )

                except Exception as exc:

                    st.error(
                        f"Synthetic generation failed: {exc}"
                    )

                    st.caption(
                        "Check the dataset's column types and values, then try again."
                    )

        if st.session_state.synthetic_df is not None:

            render_markdown("---")

            render_markdown(
                "### Generation result"
            )

            synthetic = st.session_state.synthetic_df

            a, b, c = st.columns(3)

            a.metric(
                "Synthetic records",
                f"{len(synthetic):,}"
            )

            b.metric(
                "Features generated",
                f"{len(synthetic.columns):,}"
            )

            c.metric(
                "Original records",
                f"{len(df):,}"
            )

            st.dataframe(
                synthetic.head(15),
                use_container_width=True
            )

            st.info(
                "Your generated dataset is ready. Open Evaluation to compare it with the original dataset."
            )

            if st.button(
                "Continue to evaluation",
                type="primary"
            ):

                set_page("Evaluation")

                st.rerun()


# ============================================================
# EVALUATION PAGE
# ============================================================

elif page == "Evaluation":

    render_markdown(
        '<div class="eyebrow">WORKSPACE / VALIDATION</div>',
        unsafe_allow_html=True
    )

    render_markdown(
        '<div class="section-heading">Synthetic data evaluation</div>',
        unsafe_allow_html=True
    )

    if (
        st.session_state.raw_df is None
        or st.session_state.synthetic_df is None
    ):

        st.info(
            "Complete dataset analysis and synthetic generation before running evaluation."
        )

        if st.button("Open Dataset Workspace"):

            set_page("Dataset Workspace")

            st.rerun()

    else:

        st.write(
            "Evaluate whether the generated data retains useful distribution patterns and screen for potentially close records."
        )

        if st.button(
            "Run evaluation",
            type="primary"
        ):

            with st.spinner(
                "Comparing distributions and screening privacy risk..."
            ):

                numeric_result, categorical_result = compare_distributions(
                    st.session_state.raw_df,
                    st.session_state.synthetic_df
                )

                privacy_result = privacy_screen(
                    st.session_state.raw_df,
                    st.session_state.synthetic_df
                )

                st.session_state.evaluation = {

                    "numeric": numeric_result,

                    "categorical": categorical_result,

                    "privacy": privacy_result

                }

            st.success(
                "Evaluation completed."
            )

        if st.session_state.evaluation is not None:

            result = st.session_state.evaluation

            numeric_result = result["numeric"]

            categorical_result = result["categorical"]

            privacy = result["privacy"]

            if not numeric_result.empty:

                render_markdown(
                    "### Numerical distribution similarity"
                )

                st.dataframe(
                    numeric_result,
                    use_container_width=True,
                    hide_index=True
                )

                st.bar_chart(
                    numeric_result.set_index("Feature")[
                        "Distribution similarity (%)"
                    ]
                )

            if not categorical_result.empty:

                render_markdown(
                    "### Categorical distribution similarity"
                )

                st.dataframe(
                    categorical_result,
                    use_container_width=True,
                    hide_index=True
                )

                st.bar_chart(
                    categorical_result.set_index("Feature")[
                        "Distribution similarity (%)"
                    ]
                )

            render_markdown("---")

            render_markdown(
                "### Preliminary privacy-risk screening"
            )

            if privacy["available"]:

                x1, x2, x3 = st.columns(3)

                x1.metric(
                    "Potentially close records",
                    f"{privacy['flagged']:,}"
                )

                x2.metric(
                    "Screening flag rate",
                    f"{privacy['flagged_pct']:.2f}%"
                )

                x3.metric(
                    "Original baseline mean distance",
                    f"{privacy['baseline_mean']:.4f}"
                )

                st.caption(
                    f"Average synthetic-to-original nearest-neighbour distance: "
                    f"{privacy['synthetic_mean']:.4f}. "
                    f"Screening threshold: {privacy['threshold']:.4f}."
                )

                st.caption(
                    "Numerical features used: "
                    + ", ".join(privacy["features_used"])
                )

            else:

                st.info(
                    privacy["reason"]
                )

            render_markdown(
                """
                <div class="warning">

                <b>Interpretation limit</b><br>

                These are preliminary checks, not a formal
                privacy guarantee or a complete statistical
                fidelity assessment.

                Distribution similarity does not prove that
                individual-level relationships are preserved.

                A low screening flag rate does not prove that
                disclosure risk is zero.

                </div>
                """,
                unsafe_allow_html=True
            )


# ============================================================
# EXPORT CENTER
# ============================================================

elif page == "Export Center":

    render_markdown(
        '<div class="eyebrow">WORKSPACE / DELIVERY</div>',
        unsafe_allow_html=True
    )

    render_markdown(
        '<div class="section-heading">Export center</div>',
        unsafe_allow_html=True
    )

    if st.session_state.synthetic_df is None:

        st.info(
            "Generate a synthetic dataset before using the export center."
        )

        if st.button("Open Dataset Workspace"):

            set_page("Dataset Workspace")

            st.rerun()

    else:

        synthetic = st.session_state.synthetic_df

        render_markdown(
            f"""
            <div class="notice">

                <b>Generated dataset ready</b><br>

                {len(synthetic):,} synthetic records ·
                {len(synthetic.columns):,} features

            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("")

        render_markdown(
            "### Synthetic dataset"
        )

        st.dataframe(
            synthetic.head(20),
            use_container_width=True
        )

        st.download_button(
            "Download synthetic dataset (CSV)",

            data=to_csv_bytes(synthetic),

            file_name="synthora_synthetic_dataset.csv",

            mime="text/csv",

            type="primary",

            use_container_width=True
        )

        if st.session_state.evaluation is not None:

            render_markdown("---")

            render_markdown(
                "### Evaluation reports"
            )

            result = st.session_state.evaluation

            if not result["numeric"].empty:

                st.download_button(
                    "Download numerical similarity report",

                    data=to_csv_bytes(
                        result["numeric"]
                    ),

                    file_name="synthora_numerical_similarity.csv",

                    mime="text/csv"
                )

            if not result["categorical"].empty:

                st.download_button(
                    "Download categorical similarity report",

                    data=to_csv_bytes(
                        result["categorical"]
                    ),

                    file_name="synthora_categorical_similarity.csv",

                    mime="text/csv"
                )

            privacy = result["privacy"]

            privacy_report = pd.DataFrame([{

                "available": privacy.get("available"),

                "potentially_close_records": privacy.get("flagged"),

                "screening_flag_rate_percent": privacy.get("flagged_pct"),

                "original_baseline_mean_distance": privacy.get("baseline_mean"),

                "synthetic_mean_nearest_distance": privacy.get("synthetic_mean"),

                "screening_threshold": privacy.get("threshold"),

                "features_used": ", ".join(
                    privacy.get("features_used", [])
                ),

                "note": "Preliminary screening only; not a formal privacy guarantee."

            }])

            st.download_button(
                "Download privacy screening report",

                data=to_csv_bytes(privacy_report),

                file_name="synthora_privacy_screening.csv",

                mime="text/csv"
            )

        else:

            st.caption(
                "Run Evaluation to enable downloadable evaluation reports."
            )

        render_markdown("---")

        st.caption(
            "Before sharing generated data, review the dataset's sensitivity, "
            "your organisation's governance requirements and the limitations "
            "of the evaluation results."
        )
