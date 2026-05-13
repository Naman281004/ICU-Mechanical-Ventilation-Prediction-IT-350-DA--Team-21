import os
import warnings
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

warnings.filterwarnings("ignore")


VITAL_ITEMIDS = {
    "heart_rate": [211, 220045],
    "sbp": [51, 442, 455, 6701, 220179, 220050],
    "dbp": [8368, 8440, 8441, 8555, 220180, 220051],
    "mbp": [52, 443, 456, 6702, 220181, 220052],
    "spo2": [646, 220277],
    "resp_rate": [615, 618, 220210, 224690],
    "temperature": [223761, 678, 223762, 676],
}

VENT_ITEMIDS = [
    720, 223849,
    445, 448, 449, 450, 1340, 1486, 1600, 224687,
    639, 654, 681, 682, 683, 684, 224685, 224684, 224686,
    218, 436, 535, 543, 444, 459, 224697, 224695, 224696,
    5865, 5866, 224738, 224419, 224750, 227187,
    190, 3420, 3422, 223835,
    506, 686, 220339,
]

LAB_ITEMIDS = {
    "wbc": [51300, 51301],
    "hemoglobin": [51222],
    "hematocrit": [51221],
    "platelet": [51265],
    "sodium": [50983],
    "potassium": [50971],
    "chloride": [50902],
    "bicarbonate": [50882],
    "bun": [51006],
    "creatinine": [50912],
    "glucose": [50931, 50809],
    "lactate": [50813],
}


def load_raw_tables(data_dir: str) -> dict:
    tables = {}
    filenames = [
        "PATIENTS", "ADMISSIONS", "ICUSTAYS",
        "CHARTEVENTS", "LABEVENTS", "DIAGNOSES_ICD",
    ]
    for name in filenames:
        path = os.path.join(data_dir, f"{name}.csv")
        if os.path.exists(path):
            print(f"  Loading {name}.csv ...")
            if name == "CHARTEVENTS":
                tables[name] = pd.read_csv(
                    path,
                    usecols=["subject_id", "hadm_id", "icustay_id",
                             "itemid", "charttime", "valuenum"],
                    low_memory=False,
                )
            else:
                tables[name] = pd.read_csv(path, low_memory=False)
        else:
            print(f"  WARNING: {name}.csv not found at {path}")
    return tables


def build_cohort(tables: dict) -> pd.DataFrame:
    patients = tables["PATIENTS"][["subject_id", "gender", "dob", "dod", "expire_flag"]].copy()
    admissions = tables["ADMISSIONS"][[
        "subject_id", "hadm_id", "admittime", "dischtime", "deathtime",
        "admission_type", "ethnicity", "hospital_expire_flag",
    ]].copy()
    icustays = tables["ICUSTAYS"][[
        "subject_id", "hadm_id", "icustay_id",
        "first_careunit", "last_careunit", "los",
    ]].copy()

    cohort = icustays.merge(admissions, on=["subject_id", "hadm_id"], how="left")
    cohort = cohort.merge(patients, on="subject_id", how="left")

    cohort["admittime"] = pd.to_datetime(cohort["admittime"], errors="coerce")
    cohort["dob"] = pd.to_datetime(cohort["dob"], errors="coerce")
    cohort["age"] = cohort["admittime"].dt.year - cohort["dob"].dt.year
    cohort.loc[cohort["age"] > 200, "age"] = 90.0
    cohort.loc[cohort["age"] < 0, "age"] = np.nan

    print(f"  Cohort size: {len(cohort)} ICU stays")
    return cohort


def define_target(tables: dict, cohort: pd.DataFrame) -> pd.DataFrame:
    chart = tables["CHARTEVENTS"]
    vent_events = chart[chart["itemid"].isin(VENT_ITEMIDS)]
    vent_stays = vent_events["icustay_id"].dropna().unique()
    cohort["mech_vent"] = cohort["icustay_id"].isin(vent_stays).astype(int)
    print(f"  Target distribution -- Ventilated: {cohort['mech_vent'].sum()}, "
          f"Not ventilated: {(cohort['mech_vent'] == 0).sum()}")
    return cohort


def extract_vital_features(tables: dict, cohort: pd.DataFrame) -> pd.DataFrame:
    chart = tables["CHARTEVENTS"]
    all_vital_ids = [vid for ids in VITAL_ITEMIDS.values() for vid in ids]
    vitals_df = chart[chart["itemid"].isin(all_vital_ids)].copy()
    vitals_df = vitals_df.dropna(subset=["valuenum", "icustay_id"])

    id_to_name = {}
    for name, ids in VITAL_ITEMIDS.items():
        for vid in ids:
            id_to_name[vid] = name
    vitals_df["vital_name"] = vitals_df["itemid"].map(id_to_name)

    agg_funcs = {"valuenum": ["mean", "min", "max", "last"]}
    vital_features = (
        vitals_df.groupby(["icustay_id", "vital_name"])
        .agg(agg_funcs)
        .reset_index()
    )
    vital_features.columns = [
        "icustay_id", "vital_name", "mean", "min", "max", "last"
    ]

    vital_wide = vital_features.pivot_table(
        index="icustay_id",
        columns="vital_name",
        values=["mean", "min", "max", "last"],
    )
    vital_wide.columns = [f"{stat}_{vital}" for stat, vital in vital_wide.columns]
    vital_wide = vital_wide.reset_index()

    cohort = cohort.merge(vital_wide, on="icustay_id", how="left")
    print(f"  Extracted {len(vital_wide.columns) - 1} vital sign features")
    return cohort


def extract_lab_features(tables: dict, cohort: pd.DataFrame) -> pd.DataFrame:
    if "LABEVENTS" not in tables:
        print("  WARNING: LABEVENTS not available, skipping lab features")
        return cohort

    labs = tables["LABEVENTS"].copy()
    all_lab_ids = [lid for ids in LAB_ITEMIDS.values() for lid in ids]
    labs = labs[labs["itemid"].isin(all_lab_ids)].copy()
    labs = labs.dropna(subset=["valuenum"])

    id_to_name = {}
    for name, ids in LAB_ITEMIDS.items():
        for lid in ids:
            id_to_name[lid] = name
    labs["lab_name"] = labs["itemid"].map(id_to_name)

    lab_agg = (
        labs.groupby(["hadm_id", "lab_name"])["valuenum"]
        .agg(["mean", "min", "max"])
        .reset_index()
    )
    lab_wide = lab_agg.pivot_table(
        index="hadm_id",
        columns="lab_name",
        values=["mean", "min", "max"],
    )
    lab_wide.columns = [f"lab_{stat}_{lab}" for stat, lab in lab_wide.columns]
    lab_wide = lab_wide.reset_index()

    cohort = cohort.merge(lab_wide, on="hadm_id", how="left")
    print(f"  Extracted {len(lab_wide.columns) - 1} lab features")
    return cohort


def clean_and_encode(cohort: pd.DataFrame) -> pd.DataFrame:
    cohort["gender_M"] = (cohort["gender"] == "M").astype(int)

    if "admission_type" in cohort.columns:
        admit_dummies = pd.get_dummies(
            cohort["admission_type"], prefix="admit", drop_first=True
        ).astype(int)
        cohort = pd.concat([cohort, admit_dummies], axis=1)

    if "first_careunit" in cohort.columns:
        care_dummies = pd.get_dummies(
            cohort["first_careunit"], prefix="careunit", drop_first=True
        ).astype(int)
        cohort = pd.concat([cohort, care_dummies], axis=1)

    if "ethnicity" in cohort.columns:
        cohort["ethnicity_simple"] = cohort["ethnicity"].apply(_simplify_ethnicity)
        eth_dummies = pd.get_dummies(
            cohort["ethnicity_simple"], prefix="eth", drop_first=True
        ).astype(int)
        cohort = pd.concat([cohort, eth_dummies], axis=1)

    drop_cols = [
        "subject_id", "hadm_id", "icustay_id", "row_id",
        "admittime", "dischtime", "deathtime", "dob", "dod",
        "gender", "ethnicity", "ethnicity_simple",
        "admission_type", "first_careunit", "last_careunit",
        "mech_vent",
    ]
    feature_cols = [c for c in cohort.columns if c not in drop_cols]

    threshold = len(feature_cols) * 0.5
    mask = cohort[feature_cols].notna().sum(axis=1) >= threshold
    cohort = cohort[mask].copy()
    print(f"  After dropping high-missingness rows: {len(cohort)} stays")

    for col in feature_cols:
        if cohort[col].isna().any():
            median_val = cohort[col].median()
            cohort[col] = cohort[col].fillna(median_val)

    return cohort, feature_cols


def _simplify_ethnicity(eth: str) -> str:
    if pd.isna(eth):
        return "OTHER"
    eth = eth.upper()
    if "WHITE" in eth:
        return "WHITE"
    elif "BLACK" in eth:
        return "BLACK"
    elif "HISPANIC" in eth or "LATINO" in eth:
        return "HISPANIC"
    elif "ASIAN" in eth:
        return "ASIAN"
    else:
        return "OTHER"


def prepare_data(data_dir: str):
    print("=" * 60)
    print("PHASE 1: Data Loading & Processing")
    print("=" * 60)

    print("\n[1/6] Loading raw tables...")
    tables = load_raw_tables(data_dir)

    print("\n[2/6] Building cohort...")
    cohort = build_cohort(tables)

    print("\n[3/6] Defining target variable (mechanical ventilation)...")
    cohort = define_target(tables, cohort)

    print("\n[4/6] Extracting vital sign features...")
    cohort = extract_vital_features(tables, cohort)

    print("\n[5/6] Extracting lab features...")
    cohort = extract_lab_features(tables, cohort)

    print("\n[6/6] Cleaning and encoding features...")
    cohort, feature_cols = clean_and_encode(cohort)

    X = cohort[feature_cols].values
    y = cohort["mech_vent"].values
    feature_names = feature_cols

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print(f"\n  Final dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"  Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
    print(f"  Target balance -- Train: {y_train.sum()}/{len(y_train)} ventilated "
          f"({100 * y_train.mean():.1f}%)")

    return X_train, X_test, y_train, y_test, feature_names, cohort, scaler
