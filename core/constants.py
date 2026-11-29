"""Constants shared by training (core.framework) and inference (core.predictor).

Every name and formula here is copied from the research notebooks
(research/notebooks/02_5C_HFS_ABTT.ipynb, section 3 and 5.5). The column
spelling ``Alkaline_Phosphotase`` is the one used by the notebooks and by the
saved scaler; it must not be "corrected" or the fitted objects stop matching.
"""

EPS = 1e-8

# Raw columns, in ILPD order (notebook 02, ``original_features``).
ORIGINAL_FEATURES = [
    "Age",
    "Gender",
    "Total_Bilirubin",
    "Direct_Bilirubin",
    "Alkaline_Phosphotase",
    "ALT",
    "AST",
    "Total_Proteins",
    "Albumin",
    "Albumin_Globulin_Ratio",
]

# Columns that are winsorized and scaled (notebook 02, ``continuous_cols``).
CONTINUOUS_COLS = [
    "Age",
    "Total_Bilirubin",
    "Direct_Bilirubin",
    "Alkaline_Phosphotase",
    "ALT",
    "AST",
    "Total_Proteins",
    "Albumin",
    "Albumin_Globulin_Ratio",
]

ENGINEERED_FEATURES = [
    "De_Ritis_Ratio",
    "Globulin_Gap",
    "Bilirubin_Ratio",
    "ALBI_Proxy",
    "Liver_Stress_Score",
    "Liver_Enzyme_Load",
]

ALL_CONT_ENGINEERED = CONTINUOUS_COLS + ENGINEERED_FEATURES

# Which original laboratory inputs each feature needs (notebook 02, 5.5).
FEATURE_SOURCES = {
    "Age": {"Age"},
    "Gender": {"Gender"},
    "Total_Bilirubin": {"Total_Bilirubin"},
    "Direct_Bilirubin": {"Direct_Bilirubin"},
    "Alkaline_Phosphotase": {"Alkaline_Phosphotase"},
    "ALT": {"ALT"},
    "AST": {"AST"},
    "Total_Proteins": {"Total_Proteins"},
    "Albumin": {"Albumin"},
    "Albumin_Globulin_Ratio": {"Albumin_Globulin_Ratio"},
    "De_Ritis_Ratio": {"AST", "ALT"},
    "Globulin_Gap": {"Total_Proteins", "Albumin"},
    "Bilirubin_Ratio": {"Direct_Bilirubin", "Total_Bilirubin"},
    "ALBI_Proxy": {"Total_Bilirubin", "Albumin"},
    "Liver_Stress_Score": {"AST", "ALT", "Albumin"},
    "Liver_Enzyme_Load": {"AST", "ALT", "Alkaline_Phosphotase"},
}

# Units as used in the ILPD dataset. A hospital dataset must use the same units.
UNITS = {
    "Age": "years",
    "Gender": "",
    "Total_Bilirubin": "mg/dL",
    "Direct_Bilirubin": "mg/dL",
    "Alkaline_Phosphotase": "IU/L",
    "ALT": "IU/L",
    "AST": "IU/L",
    "Total_Proteins": "g/dL",
    "Albumin": "g/dL",
    "Albumin_Globulin_Ratio": "ratio",
}

DISPLAY_NAMES = {
    "Age": "Age",
    "Gender": "Gender",
    "Total_Bilirubin": "Total Bilirubin",
    "Direct_Bilirubin": "Direct Bilirubin",
    "Alkaline_Phosphotase": "Alkaline Phosphatase (ALP)",
    "ALT": "ALT (SGPT)",
    "AST": "AST (SGOT)",
    "Total_Proteins": "Total Proteins",
    "Albumin": "Albumin",
    "Albumin_Globulin_Ratio": "Albumin/Globulin Ratio",
    "De_Ritis_Ratio": "De Ritis Ratio (AST/ALT)",
    "Globulin_Gap": "Globulin Gap",
    "Bilirubin_Ratio": "Bilirubin Ratio (Direct/Total)",
    "ALBI_Proxy": "ALBI Proxy",
    "Liver_Stress_Score": "Liver Stress Score ((AST+ALT)/Albumin)",
    "Liver_Enzyme_Load": "Liver Enzyme Load",
}

# Gender encoding used by notebooks 02/04: Male = 1, Female = 0.
GENDER_CODES = {"Male": 1, "Female": 0}

POSITIVE_LABEL = "Liver disease"
NEGATIVE_LABEL = "Non-liver"


def required_inputs_for(features):
    """Original inputs needed to compute ``features`` (notebook 02, get_required_sources)."""
    sources = set()
    for f in features:
        sources |= FEATURE_SOURCES.get(f, {f})
    return sorted(sources)
