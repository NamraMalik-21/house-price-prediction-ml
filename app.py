from pathlib import Path
import io
import time
import joblib
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
import streamlit as st
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.linear_model import Ridge, Lasso, LinearRegression, ElasticNet, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, plot_tree
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor,
                              RandomForestClassifier, GradientBoostingClassifier,
                              AdaBoostClassifier)
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier, NearestNeighbors
from sklearn.svm import SVR, SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.inspection import permutation_importance
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score, confusion_matrix,
                             ConfusionMatrixDisplay, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, accuracy_score,
                             classification_report)
from preprocessing import build, predict_price
from streamlit_option_menu import option_menu
import theme

st.set_page_config(page_title="House Price ML", page_icon="🏠", layout="wide")
theme.apply()
DATA = Path(__file__).parent / "data" / "train.csv"
BLUE, CYAN, PINK, GREEN = "#3a7bff", "#00d4ff", "#ff4ecd", "#00ffa3"


# ============================================================ HELPERS
def rmse(a, b):
    return float(np.sqrt(mean_squared_error(a, b)))


def make_classes(d):
    """Cut log-price into Low / Medium / High using TRAIN quantiles (no leakage)."""
    labels = ["Low", "Medium", "High"]
    q = d["y_tr"].quantile([1/3, 2/3])

    def to_class(s):
        return pd.cut(s, bins=[-np.inf, q.iloc[0], q.iloc[1], np.inf],
                      labels=labels).astype(str).to_numpy()
    return labels, to_class(d["y_tr"]), to_class(d["y_te"])


def simple_smote(X, y, k=5, random_state=42):
    """SMOTE-like oversampling that needs only numpy + scikit-learn."""
    rng = np.random.RandomState(random_state)
    X, y = np.asarray(X), np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    X_out, y_out = [X], [y]
    for c, cnt in zip(classes, counts):
        if cnt == counts.max():
            continue
        Xc, n_new = X[y == c], counts.max() - cnt
        k_eff = min(k, len(Xc) - 1)
        if k_eff < 1:
            synth = Xc[rng.randint(0, len(Xc), n_new)]
        else:
            nn = NearestNeighbors(n_neighbors=k_eff + 1).fit(Xc)
            neigh = nn.kneighbors(Xc, return_distance=False)[:, 1:]
            base = rng.randint(0, len(Xc), n_new)
            nb = neigh[base, rng.randint(0, k_eff, n_new)]
            synth = Xc[base] + rng.rand(n_new, 1) * (Xc[nb] - Xc[base])
        X_out.append(synth)
        y_out.append(np.full(n_new, c))
    return np.vstack(X_out), np.concatenate(y_out)


def simple_undersample(X, y, random_state=42):
    """RandomUnderSampler-like: shrink every class to the minority size."""
    rng = np.random.RandomState(random_state)
    X, y = np.asarray(X), np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    idx = np.concatenate([rng.choice(np.where(y == c)[0], counts.min(), replace=False)
                          for c in classes])
    rng.shuffle(idx)
    return X[idx], y[idx]


def smote_resample(X, y):
    """Use imbalanced-learn if it works, otherwise the built-in version."""
    try:
        from imblearn.over_sampling import SMOTE
        return SMOTE(random_state=42).fit_resample(X, y)
    except Exception:
        return simple_smote(X, y)


def undersample_resample(X, y):
    try:
        from imblearn.under_sampling import RandomUnderSampler
        return RandomUnderSampler(random_state=42).fit_resample(X, y)
    except Exception:
        return simple_undersample(X, y)


# ============================================================ MODEL DEFINITIONS
def reg_models():
    # first five keep their original order (the Price predictor uses index 4)
    return {"Ridge": Ridge(alpha=10),
            "Lasso": Lasso(alpha=0.001, max_iter=10000),
            "Decision Tree (depth 6)": DecisionTreeRegressor(max_depth=6, random_state=42),
            "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
            "Gradient Boosting": GradientBoostingRegressor(random_state=42),
            "AdaBoost": AdaBoostRegressor(n_estimators=200, learning_rate=0.5, random_state=42),
            "KNN": KNeighborsRegressor(n_neighbors=7, weights="distance"),
            "SVM (SVR)": SVR(kernel="rbf", C=1.0, epsilon=0.05),
            "Linear Regression": LinearRegression(),
            "ElasticNet": ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=10000)}


def clf_models():
    return {"Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, random_state=42),
            "AdaBoost": AdaBoostClassifier(n_estimators=200, learning_rate=0.5, random_state=42),
            "KNN": KNeighborsClassifier(n_neighbors=7, weights="distance"),
            "SVM (SVC)": SVC(kernel="rbf", C=1.0, probability=True, random_state=42),
            "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                                            max_depth=3, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
            "Logistic Regression": LogisticRegression(max_iter=2000),
            "Naive Bayes": GaussianNB()}


def reg_row(name, m, d, secs=0.0):
    a, b = m.predict(d["Xtr"]), m.predict(d["Xte"])
    return {"Model": name,
            "Train RMSE": rmse(d["y_tr"], a), "Test RMSE": rmse(d["y_te"], b),
            "Train R²": r2_score(d["y_tr"], a), "Test R²": r2_score(d["y_te"], b),
            "Test MAE": mean_absolute_error(d["y_te"], b),
            "Test RMSE ($)": rmse(np.expm1(d["y_te"]), np.expm1(b)),   # back to real dollars
            "Time (s)": secs}


def clf_row(name, m, d, yc_tr, yc_te, secs=0.0):
    a, b = m.predict(d["Xtr"]), m.predict(d["Xte"])
    proba = m.predict_proba(d["Xte"])
    return {"Model": name,
            "Train Accuracy": accuracy_score(yc_tr, a), "Test Accuracy": accuracy_score(yc_te, b),
            "Precision (macro)": precision_score(yc_te, b, average="macro", zero_division=0),
            "Recall (macro)": recall_score(yc_te, b, average="macro", zero_division=0),
            "F1 (macro)": f1_score(yc_te, b, average="macro"),
            "F1 (weighted)": f1_score(yc_te, b, average="weighted"),
            "ROC-AUC (ovr)": roc_auc_score(yc_te, proba, multi_class="ovr", average="macro"),
            "Time (s)": secs}


# ============================================================ CACHED TRAINING
@st.cache_data
def load_raw():
    return pd.read_csv(DATA)


@st.cache_resource
def get_data():
    return build(load_raw())


@st.cache_resource
def train_models(_d):
    rows, fitted = [], {}
    for n, m in reg_models().items():
        t = time.time()
        m.fit(_d["Xtr"], _d["y_tr"])
        rows.append(reg_row(n, m, _d, time.time() - t))
        fitted[n] = m
    return pd.DataFrame(rows).round(4), fitted


@st.cache_resource
def train_classifiers(_d):
    labels, yc_tr, yc_te = make_classes(_d)
    rows, fitted = [], {}
    for n, m in clf_models().items():
        t = time.time()
        m.fit(_d["Xtr"], yc_tr)
        rows.append(clf_row(n, m, _d, yc_tr, yc_te, time.time() - t))
        fitted[n] = m
    table = pd.DataFrame(rows).round(4).sort_values("Test Accuracy", ascending=False)
    return table, fitted


@st.cache_resource
def cv_scores(key, _fitted, _d):
    """5-fold CV for regression models (TRAIN set only). `key` = model names (cache key)."""
    rows = []
    for n, m in _fitted.items():
        r = cross_validate(clone(m), _d["Xtr"], _d["y_tr"], cv=5, n_jobs=-1,
                           scoring={"rmse": "neg_root_mean_squared_error", "r2": "r2"})
        rows.append({"Model": n, "CV RMSE (mean)": -r["test_rmse"].mean(),
                     "CV RMSE (std)": r["test_rmse"].std(), "CV R² (mean)": r["test_r2"].mean()})
    return pd.DataFrame(rows).round(4)


@st.cache_resource
def cv_scores_clf(key, _fitted, _d):
    labels, yc_tr, yc_te = make_classes(_d)
    rows = []
    for n, m in _fitted.items():
        s = cross_validate(clone(m), _d["Xtr"], yc_tr, cv=5, scoring="accuracy", n_jobs=-1)["test_score"]
        rows.append({"Model": n, "CV Accuracy (mean)": s.mean(), "CV Accuracy (std)": s.std()})
    return pd.DataFrame(rows).round(4)


@st.cache_resource
def tune_tree(_d):
    grid = GridSearchCV(
        DecisionTreeRegressor(random_state=42),
        {"max_depth": [3, 5, 7, 10, None], "min_samples_leaf": [1, 5, 10, 20]},
        cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1)
    grid.fit(_d["Xtr"], _d["y_tr"])
    return grid.best_estimator_, grid.best_params_


@st.cache_resource
def tune_reg(_d):
    """GridSearchCV for Decision Tree, AdaBoost, KNN, SVR (TRAIN only, 5-fold)."""
    grids = {
        "Decision Tree": (DecisionTreeRegressor(random_state=42),
                          {"max_depth": [3, 5, 7, 10], "min_samples_leaf": [1, 5, 10]}),
        "AdaBoost": (AdaBoostRegressor(random_state=42),
                     {"n_estimators": [100, 200, 400], "learning_rate": [0.05, 0.1, 0.5, 1.0]}),
        "KNN": (KNeighborsRegressor(),
                {"n_neighbors": [3, 5, 7, 11, 15], "weights": ["uniform", "distance"]}),
        "SVM (SVR)": (SVR(kernel="rbf"),
                      {"C": [0.1, 1, 10, 100], "epsilon": [0.01, 0.05, 0.1],
                       "gamma": ["scale", 0.001, 0.01]})}
    out = {}
    for n, (est, g) in grids.items():
        gs = GridSearchCV(est, g, cv=5, scoring="r2", n_jobs=-1).fit(_d["Xtr"], _d["y_tr"])
        out[n + " (tuned)"] = (gs.best_estimator_, gs.best_params_)
    return out


@st.cache_resource
def tune_clf(_d):
    labels, yc_tr, yc_te = make_classes(_d)
    grids = {
        "Decision Tree": (DecisionTreeClassifier(random_state=42),
                          {"max_depth": [3, 5, 7, 10], "min_samples_leaf": [1, 5, 10]}),
        "AdaBoost": (AdaBoostClassifier(random_state=42),
                     {"n_estimators": [100, 200, 400], "learning_rate": [0.05, 0.1, 0.5, 1.0]}),
        "KNN": (KNeighborsClassifier(),
                {"n_neighbors": [3, 5, 7, 11, 15], "weights": ["uniform", "distance"]}),
        "SVM (SVC)": (SVC(kernel="rbf", probability=True, random_state=42),
                      {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.001, 0.01]})}
    out = {}
    for n, (est, g) in grids.items():
        gs = GridSearchCV(est, g, cv=5, scoring="accuracy", n_jobs=-1).fit(_d["Xtr"], yc_tr)
        out[n + " (tuned)"] = (gs.best_estimator_, gs.best_params_)
    return out


@st.cache_resource
def perm_importance(name, _model, _d, top=15):
    """Permutation importance works for ANY model (KNN, SVR, ...)."""
    pi = permutation_importance(_model, _d["Xte"], _d["y_te"], n_repeats=5,
                                random_state=42, n_jobs=-1)
    return pd.Series(pi.importances_mean, index=_d["names"]).nlargest(top)


raw = load_raw()
d = get_data()

with st.sidebar:
    st.markdown("<h2 style='text-align:center;margin-bottom:0'>🏠 House Price ML</h2>"
                "<p style='text-align:center;color:#9cc9ec;margin-top:0'>Ames Housing · Regression</p>",
                unsafe_allow_html=True)
    page = option_menu(
        None,
        ["1. Overview", "2. EDA", "3. Preprocessing", "4. Models",
         "5. Decision Tree & Fitting", "6. Confusion Matrix",
         "7. Imbalanced classes", "8. Price predictor",
         "9. Classification models", "10. Final model & summary"],
        icons=["house", "bar-chart-line", "funnel", "cpu",
               "diagram-3", "grid-3x3", "pie-chart", "currency-dollar",
               "list-check", "trophy"],
        default_index=0,
        styles={
            "container": {"background-color": "transparent", "padding": "0"},
            "icon": {"color": "#00d4ff", "font-size": "17px"},
            "nav-link": {"color": "#bfe6ff", "font-size": "15px", "border-radius": "10px",
                         "margin": "4px 0", "--hover-color": "#0b2a55"},
            "nav-link-selected": {"background": "linear-gradient(90deg,#0055ff,#00d4ff)",
                                  "color": "#02040a", "font-weight": "700",
                                  "box-shadow": "0 0 16px #00d4ffaa"},
        })
    st.caption("Machine Learning semester project")

# ================================================================ 1 OVERVIEW
if page == "1. Overview":
    theme.hero(" House Price Prediction", "Predict the sale price of a house from 79 features")
    st.write("Predict the sale price of a house from 79 features (Ames Housing dataset).")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", raw.shape[0]); c2.metric("Columns", raw.shape[1])
    c3.metric("Missing cells", int(raw.isnull().sum().sum())); c4.metric("Task", "Regression")

    st.subheader("Project pipeline")
    st.markdown("**Raw data → Cleaning → Feature engineering → Encoding → Scaling → "
                "Models → Evaluation → Prediction**")

    st.subheader("Raw data (first rows)")
    st.dataframe(raw.head(20))
    st.subheader("Statistics")
    st.dataframe(raw.describe().T)

# ================================================================ 2 EDA
elif page == "2. EDA":
    theme.hero(" Exploratory Data Analysis", "Missing values, target skewness and correlations")
    st.subheader("Missing values")
    miss = raw.isnull().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 3.5)); miss.plot(kind="bar", ax=ax)
    ax.set_ylabel("Missing count"); st.pyplot(fig)

    st.subheader("Target: SalePrice")
    st.write(f"Skewness: **{raw['SalePrice'].skew():.2f}** (right-skewed, so we apply a log transform)")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    sns.histplot(raw["SalePrice"], kde=True, ax=ax[0]); ax[0].set_title("Original")
    sns.histplot(np.log1p(raw["SalePrice"]), kde=True, ax=ax[1]); ax[1].set_title("Log-transformed")
    st.pyplot(fig)

    st.subheader("Boxplot of SalePrice")
    fig, ax = plt.subplots(figsize=(10, 2.5))
    sns.boxplot(x=raw["SalePrice"], color=CYAN, ax=ax)
    ax.set_title("Dots beyond the whiskers = outliers"); st.pyplot(fig)

    st.subheader("Top correlations with SalePrice")
    corr = raw.corr(numeric_only=True)["SalePrice"].sort_values(ascending=False)
    top = corr.head(11).index
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(raw[top].corr(), annot=True, fmt=".2f", cmap="mako", ax=ax)
    st.pyplot(fig)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Price by overall quality")
        fig, ax = plt.subplots(figsize=(5.5, 4))
        sns.boxplot(x="OverallQual", y="SalePrice", data=raw, color=BLUE, ax=ax)
        st.pyplot(fig)
    with c2:
        st.subheader("Median price by neighborhood")
        med = raw.groupby("Neighborhood")["SalePrice"].median().sort_values()
        fig, ax = plt.subplots(figsize=(5.5, 4)); med.plot(kind="barh", ax=ax, color=CYAN)
        ax.set_xlabel("Median SalePrice"); st.pyplot(fig)

    st.subheader("Price spread by neighborhood (boxplot)")
    order = raw.groupby("Neighborhood")["SalePrice"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(12, 4.5))
    sns.boxplot(x="Neighborhood", y="SalePrice", data=raw, order=order, color=BLUE, ax=ax)
    ax.tick_params(axis="x", rotation=60); st.pyplot(fig)

    st.subheader("Boxplots of key numeric features (outlier check)")
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
    for ax, col in zip(axes, ["GrLivArea", "TotalBsmtSF", "LotArea", "GarageArea"]):
        sns.boxplot(y=raw[col], ax=ax, color=CYAN); ax.set_title(col)
    plt.tight_layout(); st.pyplot(fig)

    st.subheader("Strongest numeric features vs price")
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
    for ax, col in zip(axes, ["GrLivArea", "TotalBsmtSF", "GarageArea"]):
        ax.scatter(raw[col], raw["SalePrice"], alpha=.5, c=raw["OverallQual"], cmap="cool")
        ax.set_xlabel(col); ax.set_ylabel("SalePrice"); ax.set_title(f"{col} vs SalePrice")
    plt.tight_layout(); st.pyplot(fig)

    st.subheader("Distribution of all numeric features")
    if st.checkbox("Show histograms (38 plots, takes a few seconds)"):
        raw.select_dtypes(include="number").hist(bins=30, figsize=(18, 14), color=BLUE)
        plt.tight_layout(); st.pyplot(plt.gcf()); plt.close("all")

    st.subheader("Categorical features")
    cat_choices = list(raw.select_dtypes(exclude="number").columns)
    col = st.selectbox("Choose a categorical column", cat_choices,
                       index=cat_choices.index("MSZoning") if "MSZoning" in cat_choices else 0)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    sns.countplot(x=col, data=raw, order=raw[col].value_counts().index, color=BLUE, ax=ax)
    ax.tick_params(axis="x", rotation=45); st.pyplot(fig)

# ================================================================ 3 PREPROCESSING
elif page == "3. Preprocessing":
    theme.hero(" Preprocessing", "From raw data to a model-ready matrix, with no data leakage")
    st.markdown("""
1. Removed duplicates and the `Id` column
2. Fixed data types (`MSSubClass`, `MoSold` are categories)
3. Filled "NA" with *None* where it means "feature not present"
4. Removed outliers (very large houses sold very cheap)
5. Feature engineering (`TotalSF`, `TotalBath`, `HouseAge`, `Has*` flags)
6. Ordinal encoding of quality columns
7. **Train/test split (80/20)** before anything that learns from data
8. Log transform of skewed features and target
9. Median/most-frequent imputation, StandardScaler, One-Hot Encoding
10. Dropped near-constant columns
""")
    c1, c2, c3 = st.columns(3)
    c1.metric("Columns before", raw.shape[1] - 1)
    c2.metric("Columns after", d["Xtr"].shape[1])
    c3.metric("NaN left", int(np.isnan(d["Xtr"]).sum()))
    st.write(f"Numeric: {d['n_num']} | Categorical: {d['n_cat']} | "
             f"Log-transformed: {len(d['skewed'])} columns")

    st.subheader("Sanity check before model training")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("NaN (train / test)", f"{int(np.isnan(d['Xtr']).sum())} / {int(np.isnan(d['Xte']).sum())}")
    c2.metric("Inf (train / test)", f"{int(np.isinf(d['Xtr']).sum())} / {int(np.isinf(d['Xte']).sum())}")
    c3.metric("Features match names", str(d["Xtr"].shape[1] == len(d["names"])))
    c4.metric("Target range (log)", f"{d['y_tr'].min():.2f} to {d['y_tr'].max():.2f}")

    st.subheader("Outlier removal (GrLivArea vs SalePrice)")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].scatter(raw["GrLivArea"], raw["SalePrice"], alpha=.5); ax[0].set_title("Before")
    ax[1].scatter(d["df"]["GrLivArea"], d["df"]["SalePrice"], alpha=.5, color=GREEN)
    ax[1].set_title("After"); st.pyplot(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 2.8))
    sns.boxplot(x=raw["GrLivArea"], ax=ax[0], color=BLUE); ax[0].set_title("GrLivArea boxplot: before")
    sns.boxplot(x=d["df"]["GrLivArea"], ax=ax[1], color=GREEN); ax[1].set_title("GrLivArea boxplot: after")
    st.pyplot(fig)

    st.subheader("Engineered features")
    new_feats = ["TotalSF", "TotalBath", "HouseAge", "RemodAge", "TotalPorchSF",
                 "HasPool", "Has2ndFloor", "HasGarage", "HasFireplace", "HasBasement"]
    present = [c for c in new_feats if c in d["df"].columns]
    if present:
        fig, ax = plt.subplots(figsize=(8, 5.5))
        sns.heatmap(d["df"][present + ["SalePrice"]].corr(), annot=True, fmt=".2f", cmap="mako", ax=ax)
        ax.set_title("Correlation: engineered features vs SalePrice"); st.pyplot(fig)
    else:
        st.info("Engineered columns are not stored in the cleaned dataframe returned by build().")

    st.subheader("Skewness fix")
    col = st.selectbox("Choose a column", d["skewed"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    sns.histplot(d["raw_train"][col], kde=True, ax=ax[0]); ax[0].set_title("Before")
    sns.histplot(d["X_tr"][col], kde=True, ax=ax[1]); ax[1].set_title("After log1p")
    st.pyplot(fig)

    st.subheader("Processed data (sample)")
    st.dataframe(pd.DataFrame(d["Xtr"][:10], columns=d["names"]))
    train_csv = (pd.DataFrame(d["Xtr"], columns=d["names"])
                 .assign(SalePrice_log=np.asarray(d["y_tr"])).to_csv(index=False).encode())
    test_csv = (pd.DataFrame(d["Xte"], columns=d["names"])
                .assign(SalePrice_log=np.asarray(d["y_te"])).to_csv(index=False).encode())
    c1, c2 = st.columns(2)
    c1.download_button("⬇ Download train_processed.csv", train_csv, "train_processed.csv", "text/csv")
    c2.download_button("⬇ Download test_processed.csv", test_csv, "test_processed.csv", "text/csv")

# ================================================================ 4 MODELS
elif page == "4. Models":
    theme.hero(" Model Training", "Ten regression models, tuning, cross-validation and residuals")
    with st.spinner("Training models..."):
        table, fitted = train_models(d)
    table = table.sort_values("Test R²", ascending=False)
    st.dataframe(table, use_container_width=True)
    best = table.sort_values("Test RMSE").iloc[0]
    st.success(f"Best model: **{best['Model']}** (Test R² = {best['Test R²']}, "
               f"Test RMSE = {best['Test RMSE']})")
    st.caption("RMSE and MAE are on log-price. 'Test RMSE ($)' is the error in real dollars. "
               "R² is the closest thing to 'accuracy' for regression.")

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        table.set_index("Model")["Test R²"].sort_values().plot(kind="barh", ax=ax, color=CYAN)
        ax.set_title("Test R² (higher = better)"); st.pyplot(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        table.set_index("Model")["Test RMSE"].sort_values(ascending=False).plot(kind="barh", ax=ax, color=PINK)
        ax.set_title("Test RMSE (lower = better)"); st.pyplot(fig)

    fig, ax = plt.subplots(figsize=(11, 3.5))
    x = np.arange(len(table)); w = .35
    ax.bar(x - w/2, table["Train RMSE"], w, label="Train")
    ax.bar(x + w/2, table["Test RMSE"], w, label="Test")
    ax.set_xticks(x); ax.set_xticklabels(table["Model"], rotation=25, ha="right")
    ax.set_ylabel("RMSE"); ax.legend(); ax.set_title("A big train/test gap means overfitting")
    st.pyplot(fig)

    st.subheader("Overfitting check (Train R² minus Test R²)")
    gap = table[["Model", "Train R²", "Test R²"]].copy()
    gap["Gap"] = (gap["Train R²"] - gap["Test R²"]).round(4)
    st.dataframe(gap.sort_values("Gap", ascending=False), use_container_width=True)

    st.subheader("5-fold cross-validation")
    if st.checkbox("Run cross-validation (takes a few minutes the first time)"):
        with st.spinner("Cross-validating..."):
            st.dataframe(cv_scores(tuple(fitted), fitted, d), use_container_width=True)
        st.caption("CV is done on the training set only. A small std means the model is stable.")

    st.subheader("Hyperparameter tuning (GridSearchCV)")
    if st.checkbox("Tune Decision Tree, AdaBoost, KNN and SVR (takes a few minutes the first time)"):
        with st.spinner("Running GridSearchCV..."):
            tuned = tune_reg(d)
        rows = [reg_row(n, m, d) for n, (m, p) in tuned.items()]
        tdf = pd.DataFrame(rows).round(4)
        tdf["Best params"] = [str(p) for (m, p) in tuned.values()]
        st.dataframe(tdf, use_container_width=True)

    st.subheader("Model details")
    name = st.selectbox("Model for details", list(fitted))
    m = fitted[name]
    pred = m.predict(d["Xte"])
    actual_p, pred_p = np.expm1(d["y_te"]), np.expm1(pred)
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(actual_p, pred_p, alpha=.5)
        lim = [actual_p.min(), actual_p.max()]
        ax.plot(lim, lim, "--", color=PINK); ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
        ax.set_title("Predicted vs Actual"); st.pyplot(fig)
    with c2:
        if hasattr(m, "feature_importances_"):
            imp = pd.Series(m.feature_importances_, index=d["names"]).nlargest(10)
            fig, ax = plt.subplots(figsize=(5, 4)); imp[::-1].plot(kind="barh", ax=ax)
            ax.set_title("Top 10 features"); st.pyplot(fig)
        elif hasattr(m, "coef_"):
            co = pd.Series(np.ravel(m.coef_), index=d["names"]); co = co[co.abs().nlargest(10).index]
            fig, ax = plt.subplots(figsize=(5, 4)); co[::-1].plot(kind="barh", ax=ax)
            ax.set_title("Top 10 coefficients"); st.pyplot(fig)
        else:
            with st.spinner("Computing permutation importance..."):
                imp = perm_importance(name, m, d, 10)
            fig, ax = plt.subplots(figsize=(5, 4)); imp[::-1].plot(kind="barh", ax=ax)
            ax.set_title("Top 10 features (permutation importance)"); st.pyplot(fig)

    st.subheader("Residuals (actual minus predicted price)")
    res = np.asarray(actual_p) - np.asarray(pred_p)
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        sns.histplot(res, kde=True, ax=ax); ax.set_xlabel("Error ($)")
        ax.set_title("Residual distribution"); st.pyplot(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.scatter(pred_p, res, alpha=.5); ax.axhline(0, ls="--", color=PINK)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Residual")
        ax.set_title("Residuals vs predicted"); st.pyplot(fig)
    st.metric("Mean absolute error (dollars)", f"${np.abs(res).mean():,.0f}")

# ================================================================ 5 DECISION TREE
elif page == "5. Decision Tree & Fitting":
    theme.hero(" Decision Tree & Fitting", "Underfitting, overfitting and how tuning fixes it")
    Xtr, Xte, ytr, yte = d["Xtr"], d["Xte"], d["y_tr"], d["y_te"]

    st.subheader("1. Overfitting demo: unrestricted tree vs tuned tree")
    full = DecisionTreeRegressor(random_state=42).fit(Xtr, ytr)
    with st.spinner("Tuning the tree with 5-fold cross-validation..."):
        tuned, best_params = tune_tree(d)
    rows = []
    for n, m in [("Unrestricted tree", full), ("Tuned tree (GridSearchCV)", tuned)]:
        a, b = m.predict(Xtr), m.predict(Xte)
        rows.append({"Model": n, "Train RMSE": rmse(ytr, a), "Test RMSE": rmse(yte, b),
                     "Gap (Test - Train)": rmse(yte, b) - rmse(ytr, a),
                     "Train R²": r2_score(ytr, a), "Test R²": r2_score(yte, b)})
    cmp = pd.DataFrame(rows).round(4)
    st.dataframe(cmp, use_container_width=True)
    st.info(f"Best parameters found: **{best_params}**. The unrestricted tree memorizes the "
            "training data (train error near 0) but does worse on new data. Limiting the "
            "depth and leaf size shrinks the gap.")

    fig, ax = plt.subplots(figsize=(7, 3.2))
    x = np.arange(2); w = .35
    ax.bar(x - w/2, cmp["Train RMSE"], w, label="Train")
    ax.bar(x + w/2, cmp["Test RMSE"], w, label="Test")
    ax.set_xticks(x); ax.set_xticklabels(cmp["Model"]); ax.set_ylabel("RMSE"); ax.legend()
    st.pyplot(fig)

    st.subheader("2. Underfitting vs overfitting curve")
    depths = range(1, 21); tr, te = [], []
    for k in depths:
        t = DecisionTreeRegressor(max_depth=k, random_state=42).fit(Xtr, ytr)
        tr.append(rmse(ytr, t.predict(Xtr))); te.append(rmse(yte, t.predict(Xte)))
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(depths, tr, "o-", label="Train error"); ax.plot(depths, te, "o-", label="Test error")
    ax.axvline(int(np.argmin(te)) + 1, ls="--", color=GREEN, label="Best depth")
    ax.set_xlabel("max_depth (model complexity)"); ax.set_ylabel("RMSE")
    ax.legend(); ax.grid(alpha=.3); st.pyplot(fig)
    st.caption(f"Left side: underfitting (both errors high). Best test error at depth "
               f"{int(np.argmin(te)) + 1}. Right side: overfitting (train error near 0, "
               "test error stays higher).")

    st.subheader("3. Decision tree visualization")
    depth = st.slider("Tree depth to draw", 2, 4, 3)
    small = DecisionTreeRegressor(max_depth=depth, random_state=42).fit(Xtr, ytr)
    with plt.rc_context({"figure.facecolor": "white", "axes.facecolor": "white",
                         "text.color": "black", "savefig.facecolor": "white"}):
        fig, ax = plt.subplots(figsize=(22, 8))
        plot_tree(small, feature_names=list(d["names"]), filled=True, rounded=True,
                  fontsize=9, ax=ax)
        st.pyplot(fig)
    st.caption("Each box shows the split rule, the number of samples and the average "
               "log-price. The top split is the most important feature.")

    st.subheader("4. Top features used by the tuned tree")
    imp = pd.Series(tuned.feature_importances_, index=d["names"]).nlargest(10)
    fig, ax = plt.subplots(figsize=(7, 3.8)); imp[::-1].plot(kind="barh", ax=ax)
    ax.set_title("Top 10 feature importances"); st.pyplot(fig)

# ================================================================ 6 CONFUSION MATRIX
elif page == "6. Confusion Matrix":
    theme.hero(" Confusion Matrix", "House price category: Low / Medium / High")
    st.write("A confusion matrix needs classes, and price is continuous. So prices are cut "
             "into 3 equal groups (**Low, Medium, High**) using the **training set** "
             "quantiles, and a classifier predicts the group.")
    labels, yc_tr, yc_te = make_classes(d)

    c1, c2 = st.columns(2)
    kind = c1.selectbox("Classifier", ["Decision Tree", "Random Forest"])
    depth = c2.slider("max_depth", 2, 15, 5)
    if kind == "Decision Tree":
        clf = DecisionTreeClassifier(max_depth=depth, random_state=42)
    else:
        clf = RandomForestClassifier(n_estimators=200, max_depth=depth,
                                     random_state=42, n_jobs=-1)
    clf.fit(d["Xtr"], yc_tr)
    pred = clf.predict(d["Xte"])

    c1, c2, c3 = st.columns(3)
    c1.metric("Train accuracy", f"{accuracy_score(yc_tr, clf.predict(d['Xtr'])):.3f}")
    c2.metric("Test accuracy", f"{accuracy_score(yc_te, pred):.3f}")
    c3.metric("Test macro F1", f"{f1_score(yc_te, pred, average='macro'):.3f}")

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(5, 4.2))
        ConfusionMatrixDisplay.from_predictions(yc_te, pred, labels=labels, ax=ax,
                                                cmap="winter", colorbar=False)
        ax.set_title("Counts"); st.pyplot(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(5, 4.2))
        ConfusionMatrixDisplay.from_predictions(yc_te, pred, labels=labels, ax=ax,
                                                cmap="winter", colorbar=False,
                                                normalize="true", values_format=".2f")
        ax.set_title("Normalized (share of each actual class)"); st.pyplot(fig)
    st.caption("Rows = actual class, columns = predicted class. The diagonal is correct "
               "predictions. Most mistakes are between neighbouring classes "
               "(Low/Medium, Medium/High), which makes sense because those prices are close.")

    st.subheader("Classification report")
    rep = pd.DataFrame(classification_report(yc_te, pred, labels=labels,
                                             output_dict=True, zero_division=0)).T
    st.dataframe(rep.round(3), use_container_width=True)
    st.caption("Try a very high depth for the Decision Tree: train accuracy goes to 1.0 "
               "but test accuracy drops. That is overfitting.")

# ================================================================ 7 IMBALANCED
elif page == "7. Imbalanced classes":
    theme.hero(" Imbalanced Classes", "Class weights, SMOTE and undersampling compared")
    st.write("House prices are continuous, so we create an imbalanced classification target: "
             "**Expensive = top 15% of prices**.")
    thr = d["y_tr"].quantile(0.85)
    ytr, yte = (d["y_tr"] > thr).astype(int), (d["y_te"] > thr).astype(int)
    n0, n1 = int((ytr == 0).sum()), int((ytr == 1).sum())
    c1, c2 = st.columns(2)
    c1.metric("Normal houses (train)", n0)
    c2.metric("Expensive houses (train)", n1)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(["Normal", "Expensive"], [n0, n1], color=[BLUE, PINK])
    ax.set_title("Class distribution (train)"); ax.set_ylabel("Count"); st.pyplot(fig)

    def rf(**k):
        return RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1, **k)

    # Resampling is done on TRAIN only. SMOTE/undersampling use imbalanced-learn
    # if it works, otherwise the built-in versions defined at the top of this file.
    Xs, ys = smote_resample(d["Xtr"], ytr)
    Xu, yu = undersample_resample(d["Xtr"], ytr)
    setups = {"1. Baseline": (rf(), d["Xtr"], ytr),
              "2. class_weight=balanced": (rf(class_weight="balanced"), d["Xtr"], ytr),
              "3. SMOTE": (rf(), Xs, ys),
              "4. Undersampling": (rf(), Xu, yu)}

    rows, preds, probas = [], {}, {}
    for n, (m, Xa, ya) in setups.items():
        m.fit(Xa, ya)
        p = m.predict(d["Xte"]); pr = m.predict_proba(d["Xte"])[:, 1]
        preds[n], probas[n] = p, pr
        rows.append({"Method": n, "Accuracy": accuracy_score(yte, p),
                     "Precision": precision_score(yte, p, zero_division=0),
                     "Recall": recall_score(yte, p), "F1": f1_score(yte, p),
                     "ROC-AUC": roc_auc_score(yte, pr)})
    res_df = pd.DataFrame(rows).round(3)
    st.dataframe(res_df, use_container_width=True)
    st.caption("The test set is never resampled. Judge by recall, F1 and ROC-AUC, not accuracy.")

    st.subheader("Metric comparison")
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6, 4))
        res_df.set_index("Method")[["Precision", "Recall", "F1", "ROC-AUC"]].plot(kind="bar", ax=ax)
        ax.set_ylabel("Score"); ax.tick_params(axis="x", rotation=25); ax.legend(fontsize=7)
        st.pyplot(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(res_df["Method"], res_df["F1"], color=CYAN)
        ax.bar_label(bars, fmt="%.3f"); ax.set_ylim(0, 1); ax.set_ylabel("F1 score")
        ax.set_title("F1 score by method"); ax.tick_params(axis="x", rotation=25)
        st.pyplot(fig)
    st.caption(f"Best method by F1: **{res_df.loc[res_df['F1'].idxmax(), 'Method']}** "
               f"(F1 = {res_df['F1'].max():.3f})")

    st.subheader("Confusion matrices")
    cols = st.columns(len(preds))
    for col, (n, p) in zip(cols, preds.items()):
        fig, ax = plt.subplots(figsize=(3.5, 3.2))
        ConfusionMatrixDisplay(confusion_matrix(yte, p),
                               display_labels=["Normal", "Expensive"]).plot(ax=ax, cmap="winter", colorbar=False)
        ax.set_title(n, fontsize=9); col.pyplot(fig)

    st.subheader("ROC curves")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for n, pr in probas.items():
        fpr, tpr, _ = roc_curve(yte, pr)
        ax.plot(fpr, tpr, label=f"{n} (AUC {roc_auc_score(yte, pr):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#6b7a99")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(fontsize=8); st.pyplot(fig)

    st.subheader("Classification report")
    pick = st.selectbox("Method", list(preds))
    rep = pd.DataFrame(classification_report(yte, preds[pick], target_names=["Normal", "Expensive"],
                                             output_dict=True, zero_division=0)).T
    st.dataframe(rep.round(3), use_container_width=True)

# ================================================================ 8 PREDICTOR
elif page == "8. Price predictor":
    theme.hero(" Price Predictor", "Enter house details and get an estimated price")
    _, fitted = train_models(d)
    name = st.selectbox("Model", list(fitted), index=4)
    base = d["raw_train"]
    c1, c2 = st.columns(2)
    inputs = {
        "OverallQual": c1.slider("Overall quality (1-10)", 1, 10, 6),
        "GrLivArea": c1.slider("Living area (sq ft)", 400, 4000, 1500),
        "TotalBsmtSF": c1.slider("Basement area (sq ft)", 0, 3000, 900),
        "GarageCars": c2.slider("Garage capacity (cars)", 0, 4, 2),
        "YearBuilt": c2.slider("Year built", 1880, 2010, 1990),
        "Neighborhood": c2.selectbox("Neighborhood", sorted(base["Neighborhood"].unique())),
    }
    if st.button("Predict price"):
        price = predict_price(d, fitted[name], inputs)
        st.metric("Estimated sale price", f"${price:,.0f}")
        st.caption("All other features are set to typical (median or most common) values.")

# ================================================================ 9 CLASSIFICATION MODELS
elif page == "9. Classification models":
    theme.hero(" Classification Models", "Low / Medium / High price category: 8 classifiers compared")
    labels, yc_tr, yc_te = make_classes(d)
    with st.spinner("Training classifiers..."):
        ctable, cfit = train_classifiers(d)
    st.dataframe(ctable, use_container_width=True)
    top_row = ctable.iloc[0]
    st.success(f"Best classifier by test accuracy: **{top_row['Model']}** "
               f"(accuracy = {top_row['Test Accuracy']}, macro F1 = {top_row['F1 (macro)']})")
    st.caption("Accuracy only exists for classification. For regression models use R² instead.")

    st.subheader("Metric comparison")
    fig, ax = plt.subplots(figsize=(9, 5))
    ctable.set_index("Model")[["Test Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]] \
        .sort_values("Test Accuracy").plot(kind="barh", ax=ax)
    ax.set_xlim(0.5, 1.0); ax.legend(fontsize=8); st.pyplot(fig)

    st.subheader("Confusion matrices: Decision Tree, AdaBoost, KNN, SVM")
    four = ["Decision Tree", "AdaBoost", "KNN", "SVM (SVC)"]
    cols = st.columns(4)
    for col, n in zip(cols, four):
        fig, ax = plt.subplots(figsize=(3.6, 3.3))
        cm = confusion_matrix(yc_te, cfit[n].predict(d["Xte"]), labels=labels)
        ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="winter", colorbar=False)
        ax.set_title(n, fontsize=9); col.pyplot(fig)

    st.subheader("F1 score details")
    st.write("F1 = 2 × (Precision × Recall) / (Precision + Recall). It balances precision and recall.")
    pick = st.selectbox("Model", list(cfit), index=list(cfit).index("Random Forest"))
    p_pick = cfit[pick].predict(d["Xte"])
    c1, c2, c3 = st.columns(3)
    c1.metric("F1 macro", f"{f1_score(yc_te, p_pick, average='macro'):.3f}")
    c2.metric("F1 weighted", f"{f1_score(yc_te, p_pick, average='weighted'):.3f}")
    c3.metric("Test accuracy", f"{accuracy_score(yc_te, p_pick):.3f}")
    rep = pd.DataFrame(classification_report(yc_te, p_pick, labels=labels,
                                             output_dict=True, zero_division=0)).T
    st.dataframe(rep.round(3), use_container_width=True)

    st.subheader("Hyperparameter tuning (GridSearchCV)")
    if st.checkbox("Tune Decision Tree, AdaBoost, KNN and SVC (takes a few minutes the first time)"):
        with st.spinner("Running GridSearchCV..."):
            tuned = tune_clf(d)
        rows = [clf_row(n, m, d, yc_tr, yc_te) for n, (m, p) in tuned.items()]
        tdf = pd.DataFrame(rows).round(4)
        tdf["Best params"] = [str(p) for (m, p) in tuned.values()]
        st.dataframe(tdf, use_container_width=True)

# ================================================================ 10 FINAL MODEL
else:
    theme.hero(" Final Model & Summary", "Winner chosen by cross-validation, then checked on the test set")
    st.write("The winner is chosen by **cross-validation on the training set**, so the test set "
             "stays a fair, untouched final exam.")
    labels, yc_tr, yc_te = make_classes(d)
    _, fitted = train_models(d)
    _, cfit = train_classifiers(d)
    all_reg, all_clf = dict(fitted), dict(cfit)
    if st.checkbox("Include tuned models (runs GridSearchCV the first time, cached afterwards)"):
        with st.spinner("Tuning..."):
            for n, (m, p) in tune_reg(d).items():
                all_reg[n] = m
            for n, (m, p) in tune_clf(d).items():
                all_clf[n] = m

    # ---------- regression
    st.subheader("Regression: final model")
    with st.spinner("Cross-validating regression models..."):
        cvr = cv_scores(tuple(all_reg), all_reg, d)
    st.dataframe(cvr.sort_values("CV R² (mean)", ascending=False), use_container_width=True)
    best_reg_name = cvr.sort_values("CV R² (mean)", ascending=False).iloc[0]["Model"]
    best_model = all_reg[best_reg_name]
    pred_final = best_model.predict(d["Xte"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Final regressor", best_reg_name)
    c2.metric("Test R²", f"{r2_score(d['y_te'], pred_final):.3f}")
    c3.metric("Test RMSE ($)", f"${rmse(np.expm1(d['y_te']), np.expm1(pred_final)):,.0f}")

    resid = np.asarray(d["y_te"]) - pred_final
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        ax.scatter(pred_final, resid, alpha=.5); ax.axhline(0, ls="--", color=PINK)
        ax.set_xlabel("Predicted log(SalePrice)"); ax.set_ylabel("Residual")
        ax.set_title("Residuals vs predicted (random noise around 0 = good)"); st.pyplot(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        sns.histplot(resid, kde=True, ax=ax); ax.set_title("Residual distribution (centred on 0)")
        st.pyplot(fig)

    with st.spinner("Computing permutation importance..."):
        imp_perm = perm_importance(best_reg_name, best_model, d, 15)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    imp_perm[::-1].plot(kind="barh", ax=ax, color=CYAN)
    ax.set_title(f"Permutation importance: {best_reg_name}")
    ax.set_xlabel("Drop in R² when the feature is shuffled"); st.pyplot(fig)

    # ---------- classification
    st.subheader("Classification: final model")
    with st.spinner("Cross-validating classifiers..."):
        cvc = cv_scores_clf(tuple(all_clf), all_clf, d)
    st.dataframe(cvc.sort_values("CV Accuracy (mean)", ascending=False), use_container_width=True)
    best_clf_name = cvc.sort_values("CV Accuracy (mean)", ascending=False).iloc[0]["Model"]
    best_clf = all_clf[best_clf_name]
    pred_clf = best_clf.predict(d["Xte"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Final classifier", best_clf_name)
    c2.metric("Test accuracy", f"{accuracy_score(yc_te, pred_clf):.3f}")
    c3.metric("Macro F1", f"{f1_score(yc_te, pred_clf, average='macro'):.3f}")
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ConfusionMatrixDisplay(confusion_matrix(yc_te, pred_clf, labels=labels),
                               display_labels=labels).plot(ax=ax, cmap="winter", colorbar=False)
        ax.set_title(f"Final classifier: {best_clf_name}"); st.pyplot(fig)
    with c2:
        rep = pd.DataFrame(classification_report(yc_te, pred_clf, labels=labels,
                                                 output_dict=True, zero_division=0)).T
        st.dataframe(rep.round(3), use_container_width=True)

    # ---------- summary
    st.subheader("Project summary (copy into your report)")
    st.code(
        f"Best regression model : {best_reg_name}\n"
        f"   Test R2 = {r2_score(d['y_te'], pred_final):.3f} | "
        f"RMSE (log) = {rmse(d['y_te'], pred_final):.3f}\n"
        f"Best classification   : {best_clf_name}\n"
        f"   Test accuracy = {accuracy_score(yc_te, pred_clf):.3f} | "
        f"F1 macro = {f1_score(yc_te, pred_clf, average='macro'):.3f}\n"
        f"Top 5 price drivers   : {list(imp_perm.index[:5])}", language="text")

    # ---------- downloads
    buf = io.BytesIO()
    joblib.dump({"model": best_model, "classifier": best_clf, "names": list(d["names"]),
                 "skewed_cols": d["skewed"], "prep": d["prep"] if "prep" in d else None}, buf)
    c1, c2 = st.columns(2)
    c1.download_button("⬇ Download final_model.joblib", buf.getvalue(), "final_model.joblib")
    c2.download_button("⬇ Download regression CV results (CSV)",
                       cvr.to_csv(index=False).encode(), "regression_cv_results.csv", "text/csv")