import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_selection import VarianceThreshold

NONE_COLS = ["Alley", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1",
             "BsmtFinType2", "FireplaceQu", "GarageType", "GarageFinish",
             "GarageQual", "GarageCond", "PoolQC", "Fence", "MiscFeature", "MasVnrType"]
QUAL = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
QUAL_COLS = ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
             "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC"]


def add_features(d):
    d["TotalSF"] = d["TotalBsmtSF"] + d["1stFlrSF"] + d["2ndFlrSF"]
    d["TotalBath"] = (d["FullBath"] + 0.5 * d["HalfBath"]
                      + d["BsmtFullBath"] + 0.5 * d["BsmtHalfBath"])
    d["HouseAge"] = d["YrSold"] - d["YearBuilt"]
    d["RemodAge"] = d["YrSold"] - d["YearRemodAdd"]
    d["TotalPorchSF"] = (d["OpenPorchSF"] + d["EnclosedPorch"]
                         + d["3SsnPorch"] + d["ScreenPorch"] + d["WoodDeckSF"])
    d["HasPool"] = (d["PoolArea"] > 0).astype(int)
    d["Has2ndFloor"] = (d["2ndFlrSF"] > 0).astype(int)
    d["HasGarage"] = (d["GarageArea"] > 0).astype(int)
    d["HasFireplace"] = (d["Fireplaces"] > 0).astype(int)
    d["HasBasement"] = (d["TotalBsmtSF"] > 0).astype(int)
    return d


def clean(df):
    d = df.copy().drop_duplicates().drop(columns=["Id"])
    d["MSSubClass"] = d["MSSubClass"].astype(str)
    d["MoSold"] = d["MoSold"].astype(str)
    d[NONE_COLS] = d[NONE_COLS].fillna("None")
    d["MasVnrArea"] = d["MasVnrArea"].fillna(0)
    d["GarageYrBlt"] = d["GarageYrBlt"].fillna(d["YearBuilt"])
    d = d[~((d["GrLivArea"] > 4000) & (d["SalePrice"] < 300000))].copy()
    d = add_features(d)
    for c in QUAL_COLS:
        d[c] = d[c].map(QUAL)
    d["BsmtExposure"] = d["BsmtExposure"].map({"None": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4})
    d["GarageFinish"] = d["GarageFinish"].map({"None": 0, "Unf": 1, "RFn": 2, "Fin": 3})
    fin = {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6}
    for c in ["BsmtFinType1", "BsmtFinType2"]:
        d[c] = d[c].map(fin)
    return d


def build(df_raw):
    df = clean(df_raw)
    y = np.log1p(df["SalePrice"])
    X = df.drop(columns=["SalePrice"])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    X_tr, X_te = X_tr.copy(), X_te.copy()
    raw_train = X_tr.copy()                      # before log transform

    num = X_tr.select_dtypes(include="number").columns
    sk = X_tr[num].skew().abs()
    skewed = [c for c in sk[sk > 0.75].index
              if X_tr[c].nunique() > 10 and X_tr[c].min() >= 0]
    X_tr[skewed] = np.log1p(X_tr[skewed])
    X_te[skewed] = np.log1p(X_te[skewed].clip(lower=0))

    num_cols = X_tr.select_dtypes(include="number").columns
    cat_cols = X_tr.select_dtypes(exclude="number").columns
    prep = Pipeline([
        ("columns", ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                              ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                              ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=10,
                                                   sparse_output=False))]), cat_cols)])),
        ("lowvar", VarianceThreshold(0.001))])
    Xtr = prep.fit_transform(X_tr)
    Xte = prep.transform(X_te)
    names = prep.named_steps["columns"].get_feature_names_out()
    names = names[prep.named_steps["lowvar"].get_support()]

    return dict(df=df, X_tr=X_tr, raw_train=raw_train, y_tr=y_tr, y_te=y_te,
                Xtr=Xtr, Xte=Xte, prep=prep, names=names, skewed=skewed,
                n_num=len(num_cols), n_cat=len(cat_cols))


def predict_price(d, model, inputs):
    base = d["raw_train"]
    row = {c: (base[c].median() if pd.api.types.is_numeric_dtype(base[c])
               else base[c].mode()[0]) for c in base.columns}
    row.update(inputs)
    row["GarageArea"] = 280 * row["GarageCars"]
    row["TotalSF"] = row["TotalBsmtSF"] + row["GrLivArea"]
    row["HouseAge"] = row["YrSold"] - row["YearBuilt"]
    row["HasGarage"] = int(row["GarageCars"] > 0)
    row["HasBasement"] = int(row["TotalBsmtSF"] > 0)
    x = pd.DataFrame([row])[base.columns]
    x[d["skewed"]] = np.log1p(x[d["skewed"]])
    return float(np.expm1(model.predict(d["prep"].transform(x))[0]))