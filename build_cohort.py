import polars as pl
import warnings
import os
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

WINDOW_MODE = "fixed_24h" # "rolling" or "fixed_24h"

# paths
BASE_HOSP = "mimic-iv/3.1/hosp"
BASE_ICU  = "mimic-iv/3.1/icu"
OUTPUT_DIR = "processed_data"

ID_SCHEMA = {"subject_id": pl.Int64, "hadm_id": pl.Int64, "itemid": pl.Int64}
ICU_SCHEMA = {
    "subject_id": pl.Int64, "hadm_id": pl.Int64, "stay_id": pl.Int64,
    "itemid": pl.Int64, "valuenum": pl.Float64, "value": pl.String,
    "amount": pl.Float64, "patientweight": pl.Float64,
}

# lab item ids
LAB_ITEMS = {
    50912: "creatinine",
    50971: "potassium",
    50983: "sodium",
    50882: "bicarbonate",
    51006: "bun",
    51221: "hematocrit",
    51222: "hemoglobin",
    50931: "glucose",
    50960: "magnesium",
    50893: "calcium",
    51265: "platelet",
    51301: "wbc",
}

# vital sign item ids
VITAL_ITEMS = {
    220045: "hr",
    220210: "rr",
    220179: "sbp",
    220181: "dbp",
    220277: "spo2",
    223761: "temp_f",      # Temperature Fahrenheit
}

# chronic disease ICD mapping

CHRONIC_ICD10 = {
    "dx_diabetes":        ["E10", "E11", "E12", "E13", "E14"],
    "dx_hypertension":    ["I10", "I11", "I12", "I13", "I15"],
    "dx_heart_failure":   ["I50"],
    "dx_ihd":             ["I20", "I21", "I22", "I23", "I24", "I25"],  # ischaemic heart
    "dx_chronic_lung":    ["J40", "J41", "J42", "J43", "J44", "J45", "J46", "J47"],
    "dx_liver_disease":   ["K70", "K71", "K72", "K73", "K74", "K75", "K76", "K77"],
    "dx_ckd":             ["N181", "N182", "N183", "N184"],  # CKD stages 1-4 (not ESRD)
    "dx_obesity":         ["E66"],
    "dx_cancer":          ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"],
    "dx_coagulopathy":    ["D65", "D66", "D67", "D68"],
    "dx_depression":      ["F32", "F33"],
    "dx_cerebrovascular": ["I60", "I61", "I62", "I63", "I64", "I65", "I66", "I67", "I68", "I69"],
}

CHRONIC_ICD9 = {
    "dx_diabetes":        ["250"],
    "dx_hypertension":    ["401", "402", "403", "404", "405"],
    "dx_heart_failure":   ["428"],
    "dx_ihd":             ["410", "411", "412", "413", "414"],
    "dx_chronic_lung":    ["490", "491", "492", "493", "494", "495", "496"],
    "dx_liver_disease":   ["570", "571", "572", "573"],
    "dx_ckd":             ["5851", "5852", "5853", "5854"],
    "dx_obesity":         ["2780"],
    "dx_cancer": [str(i) for i in range(140, 240)],
    "dx_coagulopathy":    ["286"],
    "dx_depression":      ["296", "311"],
    "dx_cerebrovascular": ["430", "431", "432", "433", "434", "435", "436", "437", "438"],
}

# drug class keyword mapping
DRUG_CLASSES = {
    "med_diuretic": [
        "furosemide", "bumetanide", "torsemide", "hydrochlorothiazide",
        "chlorthalidone", "metolazone", "spironolactone", "eplerenone",
        "amiloride", "triamterene", "acetazolamide", "mannitol",
    ],
    "med_vasopressor": [
        "norepinephrine", "phenylephrine", "vasopressin", "epinephrine",
        "dopamine", "dobutamine", "milrinone",
    ],
    "med_antibiotic": [
        "vancomycin", "piperacillin", "tazobactam", "meropenem",
        "cefepime", "ceftriaxone", "cefazolin", "ciprofloxacin",
        "levofloxacin", "metronidazole", "azithromycin", "ampicillin",
        "sulbactam", "gentamicin", "tobramycin", "amikacin",
        "daptomycin", "linezolid", "trimethoprim", "sulfamethoxazole",
        "clindamycin", "erythromycin", "doxycycline",
    ],
    "med_nsaid": [
        "ibuprofen", "ketorolac", "naproxen", "diclofenac", "indomethacin",
        "celecoxib", "meloxicam", "aspirin",
    ],
    "med_ace_arb": [
        "lisinopril", "enalapril", "captopril", "ramipril", "benazepril",
        "losartan", "valsartan", "irbesartan", "candesartan", "olmesartan",
        "telmisartan",
    ],
    "med_aminoglycoside": [
        "gentamicin", "tobramycin", "amikacin", "neomycin", "streptomycin",
    ],
    "med_anticoagulant": [
        "heparin", "enoxaparin", "warfarin", "rivaroxaban", "apixaban",
        "dabigatran", "fondaparinux", "argatroban", "bivalirudin",
    ],
    "med_steroid": [
        "hydrocortisone", "methylprednisolone", "prednisone", "prednisolone",
        "dexamethasone", "fludrocortisone",
    ],
    "med_insulin": [
        "insulin",
    ],
    "med_statin": [
        "atorvastatin", "rosuvastatin", "simvastatin", "pravastatin",
        "lovastatin", "fluvastatin", "pitavastatin",
    ],
    "med_opioid": [
        "morphine", "fentanyl", "hydromorphone", "oxycodone", "methadone",
        "tramadol", "codeine",
    ],
    "med_benzodiazepine": [
        "midazolam", "lorazepam", "diazepam", "alprazolam", "clonazepam",
    ],
    "med_ppi": [
        "pantoprazole", "omeprazole", "esomeprazole", "lansoprazole",
    ],
    "med_beta_blocker": [
        "metoprolol", "atenolol", "propranolol", "carvedilol", "labetalol",
        "bisoprolol", "esmolol", "nadolol", "sotalol",
    ],
    "med_ccb": [
        "amlodipine", "diltiazem", "verapamil", "nifedipine", "nicardipine",
    ],
}


# Build unified cohort  (patients + admissions + ICU stays)
def build_unified_cohort():

    print("=" * 60)
    print("[1/6] Building unified cohort ...")
    print("=" * 60)

    pts = pl.scan_csv(f"{BASE_HOSP}/patients.csv.gz", schema_overrides=ID_SCHEMA)
    adm = pl.scan_csv(f"{BASE_HOSP}/admissions.csv.gz", schema_overrides=ID_SCHEMA)
    diag = pl.scan_csv(f"{BASE_HOSP}/diagnoses_icd.csv.gz", schema_overrides=ID_SCHEMA)
    labs = pl.scan_csv(f"{BASE_HOSP}/labevents.csv.gz",
                       schema_overrides={**ID_SCHEMA, "valuenum": pl.Float64})

    # --- baseline SCr (same logic as hosp.py) ---
    scr_labs = (
        labs.filter(pl.col("itemid") == 50912)
        .select(["subject_id", "charttime", "valuenum"])
        .with_columns(pl.col("charttime").str.to_datetime())
    )
    admissions_dt = adm.select(["subject_id", "hadm_id", "admittime"]).with_columns(
        pl.col("admittime").str.to_datetime()
    )
    scr_joined = admissions_dt.join(scr_labs, on="subject_id", how="left")

    baseline_prior = (
        scr_joined
        .filter(
            (pl.col("charttime") <= pl.col("admittime"))
            & (pl.col("charttime") >= (pl.col("admittime") - pl.duration(days=7)))
        )
        .group_by("hadm_id")
        .agg(pl.col("valuenum").min().alias("baseline_prior"))
    )
    baseline_first = (
        scr_joined
        .filter(pl.col("charttime") >= pl.col("admittime"))
        .sort(["hadm_id", "charttime"])
        .group_by("hadm_id")
        .agg(pl.col("valuenum").first().alias("baseline_first"))
    )
    baseline_df = (
        admissions_dt.select(["subject_id", "hadm_id"])
        .join(baseline_prior, on="hadm_id", how="left")
        .join(baseline_first, on="hadm_id", how="left")
        .with_columns(
            pl.coalesce(["baseline_prior", "baseline_first"]).alias("baseline_scr")
        )
        .filter(
            pl.col("baseline_scr").is_not_null()
            & (pl.col("baseline_scr") >= 0.2)
            & (pl.col("baseline_scr") <= 30.0)
        )
        .select(["subject_id", "hadm_id", "baseline_scr"])
    )

    # exclude ESRD
    esrd_pts = (
        diag.filter(pl.col("icd_code").is_in(["5855", "5856", "N185", "N186"]))
        .select("subject_id").unique()
    )

    # adults with valid baseline SCr, no ESRD
    cohort = (
        adm.join(
            pts.select(["subject_id", "gender", "anchor_age", "anchor_year"]),
            on="subject_id",
        )
        .with_columns(
            (pl.col("anchor_age").cast(pl.Int32)
             + (pl.col("admittime").str.to_datetime().dt.year()
                - pl.col("anchor_year").cast(pl.Int32))
            ).alias("age")
        )
        .filter(pl.col("age") >= 18)
        .join(esrd_pts, on="subject_id", how="anti")
        .join(baseline_df, on=["subject_id", "hadm_id"], how="inner")
        .with_columns(pl.col("admittime").str.to_datetime())
    )

    # left-join ICU stays
    icu_stays = pl.scan_csv(f"{BASE_ICU}/icustays.csv.gz", schema_overrides=ICU_SCHEMA)
    icu_sel = icu_stays.select([
        "subject_id", "hadm_id", "stay_id",
        pl.col("intime").str.to_datetime().alias("icu_intime"),
        pl.col("outtime").str.to_datetime().alias("icu_outtime"),
        pl.col("los").cast(pl.Float64).alias("icu_los"),
    ])

    cohort = cohort.join(icu_sel, on=["subject_id", "hadm_id"], how="left")

    # --- weight from inputevents (for ICU patients) ---
    inputs = pl.scan_csv(f"{BASE_ICU}/inputevents.csv.gz", schema_overrides=ICU_SCHEMA)
    weight_df = (
        inputs.filter(pl.col("patientweight").is_not_null())
        .group_by("stay_id")
        .agg(pl.col("patientweight").mean().alias("weight"))
    )
    cohort = cohort.join(weight_df, on="stay_id", how="left")

    cohort = cohort.select([
        "subject_id", "hadm_id", "admittime", "age", "gender", "baseline_scr",
        "stay_id", "icu_intime", "icu_outtime", "icu_los", "weight",
    ])

    result = cohort.collect()
    print(f"  Cohort size: {len(result)} admissions, "
          f"{result['subject_id'].n_unique()} patients")
    print(f"  With ICU stay: {result.filter(pl.col('stay_id').is_not_null()).height}")
    return result


# AKI labels (KDIGO — creatinine + urine output)
def build_aki_labels(cohort):
    print("\n" + "=" * 60)
    print("[2/6] Building AKI labels (KDIGO: SCr + urine output) ...")
    print("=" * 60)

    labs_raw = pl.scan_csv(f"{BASE_HOSP}/labevents.csv.gz",
                           schema_overrides={**ID_SCHEMA, "valuenum": pl.Float64})

    # creatinine AKI events
    scr = (
        labs_raw.filter(pl.col("itemid") == 50912)
        .select(["subject_id", "hadm_id", "charttime", "valuenum"])
        .with_columns(pl.col("charttime").str.to_datetime())
        .filter(
            pl.col("hadm_id").is_not_null()
            & pl.col("valuenum").is_not_null()
            & (pl.col("valuenum") > 0) & (pl.col("valuenum") <= 30)
        )
        .collect(engine="streaming")
    )

    valid_hadm = cohort.select("hadm_id").unique()
    scr = scr.join(valid_hadm, on="hadm_id", how="inner")

    scr = scr.join(cohort.select(["hadm_id", "baseline_scr"]), on="hadm_id")
    scr = scr.sort(["hadm_id", "charttime"])

    scr_labels = (
        scr.rolling(index_column="charttime", period="48h", group_by="hadm_id")
        .agg([
            pl.col("valuenum").min().alias("min_scr_48h"),
            pl.col("valuenum").last().alias("curr_scr"),
            pl.col("baseline_scr").first().alias("base_scr"),
        ])
        .with_columns(
            pl.when(
                (pl.col("curr_scr") >= pl.col("min_scr_48h") + 0.3)
                | (pl.col("curr_scr") >= pl.col("base_scr") * 1.5)
            ).then(1).otherwise(0).alias("aki_scr")
        )
        .select(["hadm_id", "charttime", "aki_scr"])
    )

    # urine output AKI events (ICU patients only)
    icu_cohort = cohort.filter(
        pl.col("stay_id").is_not_null() & pl.col("weight").is_not_null()
    )

    outputs_raw = pl.scan_csv(f"{BASE_ICU}/outputevents.csv.gz",
                              schema_overrides=ICU_SCHEMA)
    uo = (
        outputs_raw.select(["stay_id", "charttime", "value"])
        .with_columns([
            pl.col("charttime").str.to_datetime(),
            pl.col("value").cast(pl.Float64, strict=False),
        ])
        .filter(pl.col("value").is_not_null())
        .collect(engine="streaming")
    )

    valid_stays = icu_cohort.select(["stay_id", "hadm_id", "weight"]).unique()
    uo = uo.join(valid_stays, on="stay_id", how="inner")

    uo_hourly = (
        uo.sort(["hadm_id", "charttime"])
        .group_by_dynamic("charttime", every="1h", group_by="hadm_id")
        .agg(pl.col("value").sum().alias("hourly_uo"))
        .join(uo.select(["hadm_id", "weight"]).unique(), on="hadm_id")
        .with_columns((pl.col("hourly_uo") / pl.col("weight")).alias("uo_rate"))
    )

    uo_labels = (
        uo_hourly.sort(["hadm_id", "charttime"])
        .rolling(index_column="charttime", period="6h", group_by="hadm_id")
        .agg(pl.col("uo_rate").mean().alias("uo_avg_6h"))
        .with_columns(
            pl.when(pl.col("uo_avg_6h") < 0.5).then(1).otherwise(0).alias("aki_uo")
        )
        .select(["hadm_id", "charttime", "aki_uo"])
    )

    # merge SCr + UO labels
    # Resample both to 1-hour grid per hadm_id, then combine
    all_times = pl.concat([
        scr_labels.select(["hadm_id", "charttime"]),
        uo_labels.select(["hadm_id", "charttime"]),
    ]).unique().sort(["hadm_id", "charttime"])

    scr_sorted = scr_labels.sort(["hadm_id", "charttime"]).with_columns(
        pl.col("charttime").set_sorted()
    )
    uo_sorted = uo_labels.sort(["hadm_id", "charttime"]).with_columns(
        pl.col("charttime").set_sorted()
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        merged = (
            all_times
            .sort(["hadm_id", "charttime"])
            .with_columns(pl.col("charttime").set_sorted())
            .join_asof(scr_sorted, on="charttime", by="hadm_id", strategy="backward")
            .join_asof(uo_sorted, on="charttime", by="hadm_id", strategy="backward")
        )

    merged = merged.with_columns(
        pl.max_horizontal("aki_scr", "aki_uo").fill_null(0).alias("aki_event")
    )

    first_aki_onset = (
        merged.filter(pl.col("aki_event") == 1)
        .group_by("hadm_id")
        .agg(pl.col("charttime").min().alias("first_aki_time"))
    )

    merged_with_boundary = merged.join(first_aki_onset, on="hadm_id", how="left")

    if WINDOW_MODE == "fixed_24h":
        print("  Using Fixed 24h Observation Window logic...")
        
        # 1. 创建固定观察点：设定为病人入院时间 (admittime) 往后推 24 小时
        obs_df = cohort.select(["hadm_id", "admittime"]).with_columns(
            (pl.col("admittime") + pl.duration(hours=24)).alias("charttime")
        )
        
        # 2. 将观察点与病人的第一次AKI发病时间结合
        fixed_labels = obs_df.join(first_aki_onset, on="hadm_id", how="left")
        
        # 3. 核心步骤：过滤掉在观察期（前24小时）内就已经发生AKI的病人
        fixed_labels = fixed_labels.filter(
            pl.col("first_aki_time").is_null() | (pl.col("first_aki_time") > pl.col("charttime"))
        )
        
        # 4. 生成标签：如果在观察期后有 first_aki_time，则标记为1，否则为0
        labels_final = fixed_labels.with_columns(
            pl.when(pl.col("first_aki_time").is_not_null())
            .then(1).otherwise(0).alias("future_aki_label")
        ).select(["hadm_id", "charttime", "future_aki_label"])
    
    else:
        n_total = merged.height
        n_aki_patients = first_aki_onset.height
        n_post = merged_with_boundary.filter(
            pl.col("first_aki_time").is_not_null()
            & (pl.col("charttime") >= pl.col("first_aki_time"))
        ).height
        print(f"  AKI onset boundary: {n_aki_patients} admissions have AKI events")
        print(f"  Time points: {n_total} total, {n_total - n_post} pre-onset, "
            f"{n_post} post-onset to discard")

        PRED_WINDOW = "24h"
        future_labels = (
            merged.sort(["hadm_id", "charttime"])
            .rolling(
                index_column="charttime",
                period=PRED_WINDOW,
                offset="0h",
                group_by="hadm_id",
            )
            .agg(pl.col("aki_event").max().alias("future_aki_label"))
            .with_columns(
                pl.col("future_aki_label").shift(-1).over("hadm_id")
            )
        )

        future_with_boundary = future_labels.join(first_aki_onset, on="hadm_id", how="left")
        labels_final = (
            future_with_boundary.filter(
                pl.col("first_aki_time").is_null()
                | (pl.col("charttime") < pl.col("first_aki_time"))
            )
            .select(["hadm_id", "charttime", "future_aki_label"])
            .drop_nulls(subset=["future_aki_label"])
        )

    n_pos = labels_final.filter(pl.col("future_aki_label") == 1).height
    n_neg = labels_final.filter(pl.col("future_aki_label") == 0).height
    print(f"  Label distribution: AKI={n_pos}, No-AKI={n_neg}, "
          f"ratio={n_pos/(n_pos+n_neg)*100:.1f}%")

    return labels_final


# Model 1 (Lab variables)
def build_lab_features(cohort, labels):
    print("\n" + "=" * 60)
    print("[3/6] Building Model 1 features: Lab variables ...")
    print("=" * 60)

    labs_raw = pl.scan_csv(f"{BASE_HOSP}/labevents.csv.gz",
                           schema_overrides={**ID_SCHEMA, "valuenum": pl.Float64})

    all_item_ids = list(LAB_ITEMS.keys())
    item_id_to_name = {str(k): v for k, v in LAB_ITEMS.items()}

    labs = (
        labs_raw.filter(
            pl.col("itemid").is_in(all_item_ids)
            & pl.col("hadm_id").is_not_null()
            & pl.col("valuenum").is_not_null()
        )
        .select(["hadm_id", "charttime", "itemid", "valuenum"])
        .with_columns(pl.col("charttime").str.to_datetime())
        .collect(engine="streaming")
    )

    valid_hadm = cohort.select("hadm_id").unique()
    labs = labs.join(valid_hadm, on="hadm_id", how="inner")

    # Pivot: for each (hadm_id, charttime) get per-item value
    labs = labs.with_columns(
        pl.col("itemid").cast(pl.String).replace(item_id_to_name).alias("item_name")
    )

    # Get last value per item within 24h rolling window per hadm_id
    lab_pivoted = (
        labs.sort(["hadm_id", "charttime"])
        .pivot(index=["hadm_id", "charttime"], on="item_name", values="valuenum",
               aggregate_function="last")
    )

    # Sort and set sorted for asof join
    lab_pivoted = lab_pivoted.sort(["hadm_id", "charttime"]).with_columns(
        pl.col("charttime").set_sorted()
    )

    labels_sorted = labels.sort(["hadm_id", "charttime"]).with_columns(
        pl.col("charttime").set_sorted()
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        feat_labs = labels_sorted.join_asof(
            lab_pivoted, on="charttime", by="hadm_id", strategy="backward"
        )

    # Also compute 24h rolling stats for creatinine
    scr_only = labs.filter(pl.col("item_name") == "creatinine").select(
        ["hadm_id", "charttime", "valuenum"]
    ).sort(["hadm_id", "charttime"])

    scr_rolling = (
        scr_only.rolling(index_column="charttime", period="24h", group_by="hadm_id")
        .agg([
            pl.col("valuenum").mean().alias("scr_24h_mean"),
            pl.col("valuenum").std().alias("scr_24h_std"),
            pl.col("valuenum").max().alias("scr_24h_max"),
        ])
    )
    scr_rolling = scr_rolling.sort(["hadm_id", "charttime"]).with_columns(
        pl.col("charttime").set_sorted()
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        feat_labs = feat_labs.join_asof(
            scr_rolling, on="charttime", by="hadm_id", strategy="backward"
        )

    # Add demographics + scr derived features
    demo = cohort.select(["hadm_id", "age", "gender", "baseline_scr"]).with_columns(
        pl.when(pl.col("gender") == "M").then(1).otherwise(0).alias("gender")
    )
    feat_labs = feat_labs.join(demo, on="hadm_id", how="left")
    feat_labs = feat_labs.with_columns([
        (pl.col("creatinine") / pl.col("baseline_scr")).alias("scr_ratio"),
        (pl.col("creatinine") - pl.col("baseline_scr")).alias("scr_delta"),
    ])

    # Add subject_id for group splitting
    feat_labs = feat_labs.join(
        cohort.select(["hadm_id", "subject_id"]).unique(), on="hadm_id", how="left"
    )

    print(f"  Model 1 features: {feat_labs.width} columns, {feat_labs.height} rows")
    return feat_labs


# Model 2 (+Vital signs)
def build_vital_features(cohort, model1_df):

    print("\n" + "=" * 60)
    print("[4/6] Building Model 2 features: + Vital signs ...")
    print("=" * 60)

    charts_raw = pl.scan_csv(f"{BASE_ICU}/chartevents.csv.gz",
                             schema_overrides=ICU_SCHEMA)
    vital_ids = list(VITAL_ITEMS.keys())
    vital_id_to_name = {str(k): v for k, v in VITAL_ITEMS.items()}

    # Map stay_id -> hadm_id
    stay_map = cohort.filter(pl.col("stay_id").is_not_null()).select(
        ["stay_id", "hadm_id"]
    ).unique()

    vitals = (
        charts_raw.filter(pl.col("itemid").is_in(vital_ids))
        .select(["stay_id", "charttime", "itemid", "valuenum"])
        .with_columns(pl.col("charttime").str.to_datetime())
        .filter(pl.col("valuenum").is_not_null())
        .collect(engine="streaming")
    )

    vitals = vitals.join(stay_map, on="stay_id", how="inner")

    # Outlier removal
    vitals = vitals.with_columns(
        pl.when((pl.col("itemid") == 220045) & ((pl.col("valuenum") < 20) | (pl.col("valuenum") > 300)))
          .then(None)
          .when((pl.col("itemid") == 220210) & ((pl.col("valuenum") < 4) | (pl.col("valuenum") > 60)))
          .then(None)
          .when((pl.col("itemid") == 220179) & ((pl.col("valuenum") < 40) | (pl.col("valuenum") > 300)))
          .then(None)
          .when((pl.col("itemid") == 220181) & ((pl.col("valuenum") < 20) | (pl.col("valuenum") > 200)))
          .then(None)
          .when((pl.col("itemid") == 220277) & ((pl.col("valuenum") < 50) | (pl.col("valuenum") > 100)))
          .then(None)
          .when((pl.col("itemid") == 223761) & ((pl.col("valuenum") < 90) | (pl.col("valuenum") > 110)))
          .then(None)
          .otherwise(pl.col("valuenum"))
          .alias("valuenum")
    ).drop_nulls(subset=["valuenum"])

    vitals = vitals.with_columns(
        pl.col("itemid").cast(pl.String).replace(vital_id_to_name).alias("item_name")
    )

    # Convert temp F -> C
    vitals = vitals.with_columns(
        pl.when(pl.col("item_name") == "temp_f")
          .then((pl.col("valuenum") - 32) * 5 / 9)
          .otherwise(pl.col("valuenum"))
          .alias("valuenum")
    ).with_columns(
        pl.when(pl.col("item_name") == "temp_f")
          .then(pl.lit("temp_c"))
          .otherwise(pl.col("item_name"))
          .alias("item_name")
    )

    vitals_pivot = (
        vitals.sort(["hadm_id", "charttime"])
        .pivot(index=["hadm_id", "charttime"], on="item_name", values="valuenum",
               aggregate_function="last")
    )

    # Prefix vital columns
    vital_cols = [c for c in vitals_pivot.columns if c not in ("hadm_id", "charttime")]
    rename_map = {c: f"vital_{c}" for c in vital_cols}
    vitals_pivot = vitals_pivot.rename(rename_map)

    vitals_pivot = vitals_pivot.sort(["hadm_id", "charttime"]).with_columns(
        pl.col("charttime").set_sorted()
    )

    model1_sorted = model1_df.sort(["hadm_id", "charttime"]).with_columns(
        pl.col("charttime").set_sorted()
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        model2_df = model1_sorted.join_asof(
            vitals_pivot, on="charttime", by="hadm_id", strategy="backward"
        )

    print(f"  Model 2 features: {model2_df.width} columns, {model2_df.height} rows")
    return model2_df


# Model 3 (+Chronic disease diagnoses)
def build_diagnosis_features(cohort, model2_df):
    """
    For each hadm_id, check if the patient has prior diagnoses matching
    the chronic disease categories. Creates binary (0/1) columns.
    Uses diagnosis from ALL prior admissions (before current admission).
    """
    print("\n" + "=" * 60)
    print("[5/6] Building Model 3 features: + Diagnoses ...")
    print("=" * 60)

    diag = pl.read_csv(f"{BASE_HOSP}/diagnoses_icd.csv.gz",
                       schema_overrides=ID_SCHEMA)
    adm = pl.scan_csv(f"{BASE_HOSP}/admissions.csv.gz",
                      schema_overrides=ID_SCHEMA).select(
        ["hadm_id", "subject_id",
         pl.col("admittime").str.to_datetime().alias("admittime")]
    ).collect()

    # Get admittime for current admission
    current_admit = cohort.select(["subject_id", "hadm_id", "admittime"]).unique()

    # All historical diagnoses: join diag with admissions to get admittime of each diag
    diag_with_time = diag.join(adm, on=["subject_id", "hadm_id"], how="inner")

    diag_for_cohort = (
        diag_with_time.join(
            current_admit.select(["subject_id", "hadm_id",
                                  pl.col("admittime").alias("curr_admittime")]),
            on="subject_id",
            how="inner",
            suffix="_curr"
        )
        .filter(pl.col("admittime") < pl.col("curr_admittime"))
    )

    # Map ICD codes to chronic disease categories
    dx_exprs = []
    for dx_name in CHRONIC_ICD10:
        icd10_prefixes = CHRONIC_ICD10[dx_name]
        icd9_prefixes = CHRONIC_ICD9.get(dx_name, [])

        icd10_cond = pl.lit(False)
        for prefix in icd10_prefixes:
            icd10_cond = icd10_cond | (
                (pl.col("icd_version") == 10) & pl.col("icd_code").str.starts_with(prefix)
            )

        icd9_cond = pl.lit(False)
        for prefix in icd9_prefixes:
            icd9_cond = icd9_cond | (
                (pl.col("icd_version") == 9) & pl.col("icd_code").str.starts_with(prefix)
            )

        dx_exprs.append(
            pl.when(icd10_cond | icd9_cond).then(1).otherwise(0).alias(dx_name)
        )

    dx_flags = (
        diag_for_cohort.with_columns(dx_exprs)
        .group_by("hadm_id_curr")
        .agg([pl.col(dx_name).max() for dx_name in CHRONIC_ICD10])
        .rename({"hadm_id_curr": "hadm_id"})
    )

    model3_df = model2_df.join(dx_flags, on="hadm_id", how="left")

    # set missing dx flags with 0
    for dx_name in CHRONIC_ICD10:
        model3_df = model3_df.with_columns(
            pl.col(dx_name).fill_null(0)
        )

    print(f"  Model 3 features: {model3_df.width} columns, {model3_df.height} rows")
    return model3_df


# Model 4 (+Medications by drug class)
def build_medication_features(cohort, labels, model3_df):
    """
    Build medication class features using a time cutoff per prediction row.
    - fixed_24h: use medications up to charttime
    - rolling: use medications up to charttime - 24h
    """

    if WINDOW_MODE == "fixed_24h":
        model3_for_join = model3_df.with_columns(
            pl.col("charttime").alias("med_cutoff_time")
        )
    else:
        model3_for_join = model3_df.with_columns(
            (pl.col("charttime") - pl.duration(hours=24)).alias("med_cutoff_time")
        )

    print("\n" + "=" * 60)
    print("[6/6] Building Model 4 features: + Medications ...")
    print("=" * 60)

    presc = pl.scan_csv(f"{BASE_HOSP}/prescriptions.csv.gz",
                        schema_overrides=ID_SCHEMA)

    rx = (
        presc.select(["subject_id", "hadm_id", "starttime", "drug"])
        .with_columns(pl.col("starttime").str.to_datetime())
        .filter(pl.col("starttime").is_not_null() & pl.col("drug").is_not_null())
        .collect(engine="streaming")
    )

    valid_hadm = cohort.select("hadm_id").unique()
    rx = rx.join(valid_hadm, on="hadm_id", how="inner")

    # Lowercase drug name for matching
    rx = rx.with_columns(pl.col("drug").str.to_lowercase().alias("drug_lower"))

    # Classify each prescription row into drug classes
    med_exprs = []
    for cls_name, keywords in DRUG_CLASSES.items():
        cond = pl.lit(False)
        for kw in keywords:
            cond = cond | pl.col("drug_lower").str.contains(kw, literal=True)
        med_exprs.append(pl.when(cond).then(1).otherwise(0).alias(cls_name))

    rx_classified = rx.with_columns(med_exprs)

    # Strategy: pre-aggregate per (hadm_id, starttime) drug class flags,
    # then for each label time-point use asof join with med_cutoff_time.

    med_class_cols = list(DRUG_CLASSES.keys())

    # Cumulative drug class exposure: for each hadm_id, build a running
    # max of each drug class flag over time
    rx_agg = (
        rx_classified.select(["hadm_id", "starttime"] + med_class_cols)
        .sort(["hadm_id", "starttime"])
        .group_by_dynamic("starttime", every="1h", group_by="hadm_id")
        .agg([pl.col(c).max() for c in med_class_cols])
    )

    # Compute cumulative max per hadm_id (once a drug is given, it stays 1)
    rx_cum = rx_agg.sort(["hadm_id", "starttime"])
    for c in med_class_cols:
        rx_cum = rx_cum.with_columns(
            pl.col(c).cum_max().over("hadm_id").alias(c)
        )

    # Rename starttime -> charttime for asof alignment.
    rx_cum = rx_cum.rename({"starttime": "charttime"})
    rx_cum = rx_cum.sort(["hadm_id", "charttime"]).with_columns(
        pl.col("charttime").set_sorted()
    )

    # Respect the WINDOW_MODE-specific med_cutoff_time defined above.
    model3_for_join = model3_for_join.sort(["hadm_id", "med_cutoff_time"])

    # asof join: for each row, find the latest rx_cum entry <= med_cutoff_time
    # We need to join on med_cutoff_time against rx_cum.charttime
    rx_for_join = rx_cum.rename({"charttime": "med_cutoff_time"}).with_columns(
        pl.col("med_cutoff_time").set_sorted()
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        model4_df = model3_for_join.sort(["hadm_id", "med_cutoff_time"]).with_columns(
            pl.col("med_cutoff_time").set_sorted()
        ).join_asof(
            rx_for_join, on="med_cutoff_time", by="hadm_id", strategy="backward"
        )

    model4_df = model4_df.drop("med_cutoff_time")

    # Fill missing drug class flags with 0
    for c in med_class_cols:
        model4_df = model4_df.with_columns(pl.col(c).fill_null(0))

    print(f"  Model 4 features: {model4_df.width} columns, {model4_df.height} rows")
    return model4_df


# =====================================================================
# STEP 7: Split and save
# =====================================================================
def get_feature_columns(model_level):
    """
    Returns the feature column names (excluding IDs, label, charttime)
    for each model level.
    """
    lab_feats = (
        list(LAB_ITEMS.values())
        + ["scr_24h_mean", "scr_24h_std", "scr_24h_max",
           "scr_ratio", "scr_delta", "age", "gender", "baseline_scr"]
    )
    vital_feats = [f"vital_{v}" for v in
                   ["hr", "rr", "sbp", "dbp", "spo2", "temp_c"]]
    dx_feats = list(CHRONIC_ICD10.keys())
    med_feats = list(DRUG_CLASSES.keys())

    if model_level == 1:
        return lab_feats
    elif model_level == 2:
        return lab_feats + vital_feats
    elif model_level == 3:
        return lab_feats + vital_feats + dx_feats
    elif model_level == 4:
        return lab_feats + vital_feats + dx_feats + med_feats
    else:
        raise ValueError(f"Unknown model level: {model_level}")


def split_and_save(full_df, model_level, output_dir=OUTPUT_DIR,
                   train_ratio=0.7, tune_ratio=0.15, test_ratio=0.15):
    """
    Extract features for the given model level, split by subject_id,
    and save as parquet.
    """
    prefix = f"model{model_level}"
    feat_cols = get_feature_columns(model_level)

    # Keep only feature columns that actually exist in the dataframe
    available_cols = [c for c in feat_cols if c in full_df.columns]
    missing_cols = [c for c in feat_cols if c not in full_df.columns]
    if missing_cols:
        print(f"  Warning: missing columns for {prefix}: {missing_cols}")

    id_cols = ["subject_id", "hadm_id", "charttime"]
    label_col = "future_aki_label"

    save_cols = id_cols + available_cols + [label_col]
    df = full_df.select(save_cols)

    print(f"\n  Splitting {prefix}: {len(df)} rows, "
          f"{len(available_cols)} features ...")

    os.makedirs(output_dir, exist_ok=True)

    groups = df["subject_id"].to_numpy()

    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_ratio, random_state=42)
    train_tune_idx, test_idx = next(gss_test.split(df, groups=groups))

    test_data = df.filter(pl.arange(0, pl.len()).is_in(test_idx))
    train_tune_df = df.filter(pl.arange(0, pl.len()).is_in(train_tune_idx))

    tune_rel = tune_ratio / (train_ratio + tune_ratio)
    gss_tune = GroupShuffleSplit(n_splits=1, test_size=tune_rel, random_state=42)
    train_idx, tune_idx = next(
        gss_tune.split(train_tune_df, groups=train_tune_df["subject_id"])
    )

    train_data = train_tune_df.filter(pl.arange(0, pl.len()).is_in(train_idx))
    tune_data = train_tune_df.filter(pl.arange(0, pl.len()).is_in(tune_idx))

    for name, split_df in [("train", train_data), ("tune", tune_data), ("test", test_data)]:
        path = os.path.join(output_dir, f"{prefix}_{name}.parquet")
        split_df.write_parquet(path)
        pos = split_df.filter(pl.col(label_col) == 1).height
        neg = split_df.filter(pl.col(label_col) == 0).height
        print(f"    {name.upper()}: {path}  "
              f"(rows={len(split_df)}, patients={split_df['subject_id'].n_unique()}, "
              f"AKI={pos}, No-AKI={neg})")


# =====================================================================
# MAIN
# =====================================================================
if __name__ == "__main__":
    # unified cohort
    cohort = build_unified_cohort()

    # AKI labels
    labels = build_aki_labels(cohort)

    # data load
    model1_df = build_lab_features(cohort, labels)
    model2_df = build_vital_features(cohort, model1_df)
    model3_df = build_diagnosis_features(cohort, model2_df)
    model4_df = build_medication_features(cohort, labels, model3_df)

    # split & save all 4 models
    print("\n" + "=" * 60)
    print("Splitting and saving all 4 model feature sets ...")
    print("=" * 60)

    for level in [1, 2, 3, 4]:
        split_and_save(model4_df, level)

    print("\n" + "=" * 60)
    print("Done.")
    print("=" * 60)
    for level in [1, 2, 3, 4]:
        feats = get_feature_columns(level)
        available = [c for c in feats if c in model4_df.columns]
        print(f"  Model {level}: {len(available)} features — {available}")

    print("\n" + "=" * 60)
    print("MODEL 5 (LLM-AUGMENTED FEATURES) — INTEGRATION GUIDE")
    print("=" * 60)
    print("""
To add LLM-extracted note features (Model 5):

1. Run extract_note_features.py with 24h time window to prevent leakage:
   $ python extract_note_features.py --time-window 24h

2. Load the resulting note_features.parquet and join with model4_df:
   
   note_feats = pl.read_parquet("processed_data/note_features.parquet")
   model5_df = model4_df.join(
       note_feats.select(["hadm_id"] + note_feature_cols),
       on="hadm_id",
       how="left"
   ).with_columns(
       # Fill missing note features with 0 (note may not exist)
       [pl.col(c).fill_null(0) for c in note_feature_cols]
   )

3. Then call split_and_save(model5_df, level=5) for each level

⚠️  DATA LEAKAGE RISK:
  - The 24h window mode in extract_note_features.py prevents using information
    from later in the hospital stay
  - This is CRITICAL when using fixed_24h AKI prediction (24h post-admission)
  - Without this truncation, the LLM may extract clinical outcomes that
    are causally downstream of AKI, invalidating the prediction task
  - Always run with --time-window 24h to match build_cohort.py's fixed_24h mode
""")
    print("=" * 60)
