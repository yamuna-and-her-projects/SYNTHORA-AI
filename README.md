# SYNTHORA AI                                                                                 
### Generate Intelligence. Preserve Privacy.                                                   

**An AI-powered synthetic data generation and evaluation platform for structured datasets.**

SYNTHORA AI is a Python-based application designed to generate synthetic datasets that reproduce important statistical patterns found in an original dataset, while reducing the need to directly share the original records.

The platform allows users to upload a CSV dataset, explore its characteristics, generate synthetic records, evaluate the generated data and download the results through an interactive dashboard.

---

## 1. The Problem

Data is essential for developing machine learning models, testing applications and conducting research. However, real-world datasets can contain sensitive or confidential information.

For example, a hospital may have patient records that researchers want to use for early-stage analysis or machine learning development. Sharing those original records can create privacy and governance concerns.

Simply removing names or replacing IDs may not be enough to protect individuals. At the same time, using completely random data may not preserve the statistical patterns needed for useful analysis.

This creates an important challenge:

**How can we create useful data for experimentation without directly distributing the original records?**

## 2. The Solution — SYNTHORA AI

SYNTHORA AI addresses this challenge by generating synthetic data from an uploaded dataset.

Synthetic data consists of artificially generated records that are designed to reproduce statistical characteristics and patterns learned from the original data.

Instead of directly copying the original records, a statistical generation model learns patterns from the dataset and produces new records.

SYNTHORA AI brings this process into one interactive workflow:

- Upload a structured CSV dataset.
- Analyse its columns and statistical characteristics.
- Configure the number of synthetic records.
- Generate synthetic data using a statistical model.
- Evaluate the generated data for similarity and preliminary privacy risks.
- Download the generated dataset and evaluation reports.

## 3. How SYNTHORA AI Works

The application follows a step-by-step workflow.

### Stage 1 — Dataset Upload

Users upload a CSV file through the dashboard.

The application reads the dataset and identifies its basic structure, including:

- Number of rows and columns.
- Numerical and categorical features.
- Missing values.
- Duplicate records.
- Data types and basic statistics.

### Stage 2 — Dataset Analysis

Before generating synthetic data, the original dataset is analysed.

The profiling process helps understand the distribution and characteristics of the data.

It includes numerical summaries, categorical distributions, outlier analysis and correlation information.

This stage provides a better understanding of the input dataset before generation.

### Stage 3 — Synthetic Data Generation

SYNTHORA AI currently uses the **Gaussian Copula Synthesizer**, provided by the Synthetic Data Vault (SDV) library, as its baseline generation model.

The model is fitted to the uploaded dataset.

During this process, it learns statistical relationships and distributions within the data. It then generates new records based on the learned patterns.

Users can configure the desired number of synthetic records.

The generated dataset is intended to preserve useful statistical characteristics without simply reproducing the original dataset row by row.

### Stage 4 — Synthetic Data Evaluation

Generating synthetic data is not enough. It is also important to understand how closely the generated data represents the original dataset and whether there are potential privacy concerns.

SYNTHORA AI includes two main evaluation areas.

**A. Statistical Similarity**

The project compares selected characteristics of the original and synthetic datasets.

- Kolmogorov–Smirnov (KS) statistic for numerical distributions.
- Total Variation Distance (TVD) for categorical distributions.
- Similarity scores derived from these comparisons.

These measurements help identify differences between the original and generated feature distributions.

**B. Preliminary Privacy Evaluation**

The application includes preliminary privacy-risk screening using:

- Nearest-neighbour distance analysis.
- Detection of exact duplicate records.
- Cross-dataset exact-match checks.
- Identification of potentially close synthetic records.

These checks help identify records that may deserve further investigation.

A flagged record is not proof of a privacy breach, and these checks do not provide a formal privacy guarantee.

### Stage 5 — Export

After generation and evaluation, users can access and download the synthetic dataset and available evaluation reports.

This makes the output available for further experimentation, analysis and development.

---

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| Pandas | Data loading and manipulation |
| NumPy | Numerical computation |
| SDV | Synthetic data generation |
| Gaussian Copula | Baseline synthetic generation model |
| SciPy | Statistical evaluation |
| Scikit-learn | Data processing and distance calculations |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| HTML and CSS | Dashboard styling |

## 5. Project Architecture

The project is organised into separate modules to keep dataset analysis, generation and evaluation components manageable.

```text
SYNTHORA-AI/
│
├── app.py
│
├── inspect_dataset.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── dataset_profiler.py
│   ├── visualization.py
│   ├── asie_engine.py
│   ├── synthetic_generator.py
│   ├── validate_synthetic.py
│   ├── similarity_analyzer.py
│   ├── privacy_evaluator.py
│   ├── duplicate_detector.py
│   └── privacy_summary.py
│
├── reports/
│
├── requirements.txt
│
└── README.md
```

### Understanding the Core Modules

| Module | Responsibility |
|---|---|
| `app.py` | Main Streamlit application and user interface |
| `dataset_profiler.py` | Analyses dataset structure and statistics |
| `visualization.py` | Creates visual representations of dataset characteristics |
| `asie_engine.py` | Initial rule-based model recommendation logic |
| `synthetic_generator.py` | Fits the Gaussian Copula model and generates records |
| `validate_synthetic.py` | Performs synthetic data validation |
| `similarity_analyzer.py` | Compares original and synthetic distributions |
| `privacy_evaluator.py` | Performs preliminary nearest-neighbour privacy screening |
| `duplicate_detector.py` | Checks duplicate and exact matching records |
| `privacy_summary.py` | Summarises evaluation results |

## 6. ASIE — Adaptive Synthetic Intelligence Engine

ASIE stands for **Adaptive Synthetic Intelligence Engine**.

It is the framework concept behind SYNTHORA AI.

The goal of ASIE is to help organise the synthetic data generation process by considering dataset characteristics and generation requirements.

The current implementation contains an initial rule-based recommendation approach. The baseline generation workflow uses Gaussian Copula.

Future development aims to expand ASIE into a more adaptive framework that can compare multiple synthetic data generation models and recommend suitable approaches based on dataset characteristics and evaluation results.

## 7. Initial Dataset and Experimentation

The first implementation was developed and tested using the **Bank Marketing dataset**.

The dataset contains:

- 45,211 records.
- 17 columns.
- Numerical and categorical features.
- A target column representing whether a customer subscribed to a term deposit.

The dataset provides a practical starting point for testing structured data analysis, synthetic generation and evaluation.

The application is being developed with the goal of supporting other compatible structured CSV datasets, rather than being restricted to the Bank Marketing dataset.

**Note:** The original dataset is not included in this repository. Users should provide their own authorised dataset for experimentation.

## 8. Evaluation and Observations

The initial Bank Marketing experiment generated 1,000 synthetic records using the Gaussian Copula baseline.

The evaluation process examined numerical and categorical feature distributions separately and performed preliminary privacy screening.

The initial experiment demonstrated that the generated data could reproduce several marginal statistical distributions with relatively high similarity.

However, marginal similarity alone does not establish that all relationships between features have been preserved.

Further validation is needed to assess joint relationships, downstream machine learning utility and stronger privacy properties.

## 9. Current Scope and Limitations

SYNTHORA AI is an evolving project. Its current implementation has a defined scope.

- Designed primarily for structured, single-table CSV datasets.
- Uses Gaussian Copula as its baseline generation model.
- Includes an initial rule-based ASIE recommendation component.
- Performs statistical similarity comparisons at the feature-distribution level.
- Uses preliminary privacy-risk screening rather than formal privacy guarantees.
- Does not currently implement differential privacy.
- Does not guarantee compatibility with every CSV structure or data type.

Synthetic data should not automatically be considered anonymous or risk-free. Generated data needs appropriate validation, governance and privacy assessment before real-world use.

## 10. Future Enhancements

The planned development direction includes:

- Multiple synthetic generation models, such as CTGAN and other suitable SDV models.
- More adaptive model selection and benchmarking through ASIE.
- Improved evaluation of relationships between multiple features.
- Stronger privacy assessment techniques.
- Support for additional structured data formats.
- More detailed evaluation dashboards and downloadable reports.
- Improved handling of different data types and dataset structures.

## 11. Installation and Setup

### Prerequisites

- Python
- Git
- Visual Studio Code (recommended)

### Step 1 — Clone the repository

```bash
git clone https://github.com/yamuna-and-her-projects/SYNTHORA-AI.git
cd SYNTHORA-AI
```

### Step 2 — Create a virtual environment

```bash
python -m venv .venv
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

If a requirements file is not available, install the required libraries:

```bash
pip install streamlit pandas numpy sdv scipy scikit-learn matplotlib seaborn
```

### Step 4 — Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal to access the SYNTHORA AI dashboard.

## 12. Responsible Use

SYNTHORA AI is intended for experimentation, development and learning.

Synthetic data generation does not automatically guarantee privacy, statistical equivalence or suitability for clinical and other high-stakes decisions.

Users should only upload datasets they are authorised to process and should independently assess the generated data before using it in sensitive applications.

---

## Project Vision

SYNTHORA AI explores how synthetic data generation can help make data experimentation more accessible while bringing statistical evaluation and preliminary privacy screening into the same workflow.

**Generate Intelligence. Preserve Privacy.**


-----------------------------------------------------------------------------------------------------------------------------

**- Yamuna S**

**Started date:  15.12.26**

**completion date: 20.12.26**
