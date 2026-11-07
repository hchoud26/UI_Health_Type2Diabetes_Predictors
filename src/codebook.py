"""Single source of truth for the FINAL dataset.

Every recode, grouping and label used by utils/cleaning/final_data.py lives here, and
final_data.py generates docs/DATA_KEY.md from it, so the README can't drift from the code.

Conventions
- Binary columns are 0/1 and 1 points toward RISK (the column name says what 1 means).
- Ordinal columns are 0/1/2 and a HIGHER number means higher expected diabetes risk.
- Nominal columns become 0/1 dummy columns against a stated reference group (the largest group).
- Any raw code NOT listed in a recode (including the -1 "unknown" that clean_data.py writes)
  is treated as unknown and handled by final_data.py.
"""

# Raw BRFSS 1/2 codes -> final 0/1.
RAW1_IS_1 = {1: 1, 2: 0}   # raw 1 = Yes, raw 2 = No
RAW2_IS_1 = {1: 0, 2: 1}   # raw 1 = No,  raw 2 = Yes (the _RF flags) OR a protective Yes flipped to risk


def _bin(final, raw, desc, recode, one, zero):
    return {"final": final, "raw": raw, "desc": desc, "recode": recode, "one": one, "zero": zero}


# key = column name in cleaned_diabetes_odd_years.csv
BINARY = {
    "High_BP": _bin("High_BP", "_RFHYPE5", "Told by a health professional they have high blood pressure",
                    RAW2_IS_1, "High blood pressure", "No"),
    "High_Chol": _bin("High_Chol", "_RFCHOL / _RFCHOL1", "Ever told their cholesterol is high",
                      RAW2_IS_1, "High cholesterol", "No"),
    "Heavy_Alcohol": _bin("Heavy_Alcohol", "_RFDRHV4 / _RFDRHV5",
                          "Heavy drinker (men > 2 drinks/day, women > 1 drink/day)",
                          RAW2_IS_1, "Heavy drinker", "Not heavy"),
    "Stroke": _bin("Stroke", "CVDSTRK3", "Ever told they had a stroke", RAW1_IS_1, "Yes", "No"),
    "Asthma": _bin("Asthma", "ASTHMA3", "Ever told they had asthma", RAW1_IS_1, "Yes", "No"),
    "Other_Cancer": _bin("Other_Cancer", "CHCOCNCR", "Ever told they had a cancer other than skin cancer",
                         RAW1_IS_1, "Yes", "No"),
    "Arthritis": _bin("Arthritis", "HAVARTH3", "Ever told they have arthritis", RAW1_IS_1, "Yes", "No"),
    "Depression": _bin("Depression", "ADDEPEV2", "Ever told they have a depressive disorder",
                       RAW1_IS_1, "Yes", "No"),
    "Kidney_Disease": _bin("Kidney_Disease", "CHCKIDNY", "Ever told they have kidney disease (not stones)",
                           RAW1_IS_1, "Yes", "No"),
    "Heart_Disease": _bin("Heart_Disease", "CVDINFR4 + CVDCRHD4 (derived)",
                          "Ever told they had a heart attack or coronary heart disease", RAW1_IS_1, "Yes", "No"),
    "Phys_Activity": _bin("Phys_Inactive", "_TOTINDA",
                          "No leisure-time physical activity in the past 30 days (flipped from _TOTINDA so 1 = risk)",
                          RAW2_IS_1, "Inactive", "Active"),
    "Health_Coverage": _bin("No_Coverage", "HLTHPLN1", "Has NO health care coverage (flipped so 1 = risk)",
                            RAW2_IS_1, "No coverage", "Has coverage"),
    "Skipped_Doc_Cost": _bin("Skipped_Doc_Cost", "MEDCOST",
                             "Needed a doctor in the past 12 months but could not afford it",
                             RAW1_IS_1, "Yes", "No"),
    "Fruit_Consum": _bin("Low_Fruit", "_FRUTSUM (derived)", "Eats fruit less than once per day (flipped so 1 = risk)",
                         RAW2_IS_1, "Less than daily", "Daily or more"),
    "Veg_Consum": _bin("Low_Veg", "_VEGESUM (derived)", "Eats vegetables less than once per day (flipped so 1 = risk)",
                       RAW2_IS_1, "Less than daily", "Daily or more"),
    "Sex": _bin("Male", "SEX", "Sex (judgment call: male coded 1 because BRFSS diabetes prevalence is slightly higher in men)",
                RAW1_IS_1, "Male", "Female"),
    "Veteran": _bin("Veteran", "VETERAN3", "Is a veteran (a descriptor, not a risk factor)", RAW1_IS_1, "Yes", "No"),
}

# groups = (final code, label, [raw codes]); a higher final code = higher expected risk.
ORDINAL = {
    "Age_Group": {
        "final": "Age_Group", "raw": "_AGEG5YR", "desc": "Age group",
        "groups": [(0, "18-44", [1, 2, 3, 4, 5]), (1, "45-64", [6, 7, 8, 9]), (2, "65+", [10, 11, 12, 13])],
        "raw_labels": {1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44", 6: "45-49", 7: "50-54",
                       8: "55-59", 9: "60-64", 10: "65-69", 11: "70-74", 12: "75-79", 13: "80+"},
    },
    "Income": {
        "final": "Income", "raw": "INCOME2", "desc": "Annual household income (REVERSED: 2 = lowest income = highest risk)",
        "groups": [(0, "$50,000+", [7, 8]), (1, "$25,000-$49,999", [5, 6]), (2, "Under $25,000", [1, 2, 3, 4])],
        "raw_labels": {1: "<$10k", 2: "$10-15k", 3: "$15-20k", 4: "$20-25k", 5: "$25-35k", 6: "$35-50k",
                       7: "$50-75k", 8: "$75k+"},
    },
    "Education": {
        "final": "Education", "raw": "EDUCA", "desc": "Highest education (REVERSED: 2 = least education = highest risk)",
        "groups": [(0, "College graduate", [6]), (1, "HS graduate / some college", [4, 5]),
                   (2, "Less than high school", [1, 2, 3])],
        "raw_labels": {1: "Never attended / kindergarten only", 2: "Grades 1-8", 3: "Grades 9-11",
                       4: "Grade 12 or GED", 5: "College 1-3 years", 6: "College 4+ years"},
    },
    "General_Health": {
        "final": "General_Health", "raw": "GENHLTH", "desc": "Self-rated general health",
        "groups": [(0, "Excellent / very good", [1, 2]), (1, "Good", [3]), (2, "Fair / poor", [4, 5])],
        "raw_labels": {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"},
    },
    "Smoker_Status": {
        "final": "Smoker_Status", "raw": "_SMOKER3", "desc": "Smoking status (replaces the overlapping SMOKE100 'Smoker')",
        "groups": [(0, "Never", [4]), (1, "Former", [3]), (2, "Current (every day or some days)", [1, 2])],
        "raw_labels": {1: "Current, every day", 2: "Current, some days", 3: "Former", 4: "Never"},
    },
}

# groups = (name used in dummy column, label, [raw codes]); `reference` gets no column.
NOMINAL = {
    "Race": {
        "prefix": "Race", "raw": "_RACEGR3 (2013, 2015) / _RACEGR2 (2011)", "desc": "Race / ethnicity (5-level CDC grouping)",
        "reference": "White_NH",
        "groups": [("White_NH", "White only, non-Hispanic", [1]), ("Black_NH", "Black only, non-Hispanic", [2]),
                   ("Other_NH", "Other race only, non-Hispanic", [3]),
                   ("Multiracial_NH", "Multiracial, non-Hispanic", [4]), ("Hispanic", "Hispanic", [5])],
        "raw_labels": {1: "White only, non-Hispanic", 2: "Black only, non-Hispanic",
                       3: "Other race only, non-Hispanic", 4: "Multiracial, non-Hispanic", 5: "Hispanic"},
        "note": "TO VERIFY: codes 1-3 were confirmed against CDC documentation for _RACEGR2; 4 and 5 are from the "
                "_RACEGR3 layout. Confirm 2011 uses the same 4/5 meaning before publishing.",
    },
    "Marital": {
        "prefix": "Marital", "raw": "MARITAL", "desc": "Marital status", "reference": "Partnered",
        "groups": [("Partnered", "Married or unmarried couple", [1, 6]),
                   ("Previously_married", "Divorced, widowed or separated", [2, 3, 4]),
                   ("Never_married", "Never married", [5])],
        "raw_labels": {1: "Married", 2: "Divorced", 3: "Widowed", 4: "Separated", 5: "Never married",
                       6: "Member of an unmarried couple"},
    },
    "Employment": {
        "prefix": "Employ", "raw": "EMPLOY1 / EMPLOY", "desc": "Employment status", "reference": "Employed",
        "groups": [("Employed", "Employed for wages or self-employed", [1, 2]),
                   ("Out_of_work", "Out of work or unable to work", [3, 4, 8]),
                   ("Not_in_labor_force", "Homemaker, student or retired", [5, 6, 7])],
        "raw_labels": {1: "Employed for wages", 2: "Self-employed", 3: "Out of work 1+ year", 4: "Out of work <1 year",
                       5: "Homemaker", 6: "Student", 7: "Retired", 8: "Unable to work"},
    },
    "Housing": {
        "prefix": "Housing", "raw": "RENTHOM1", "desc": "Home ownership", "reference": "Own",
        "groups": [("Own", "Own", [1]), ("Rent", "Rent", [2]), ("Other", "Other arrangement", [3])],
        "raw_labels": {1: "Own", 2: "Rent", 3: "Other arrangement"},
    },
}

NUMERIC = {
    "BMI": "Body mass index (kg/m^2), from _BMI5 / 100",
    "Phys_Health_Days": "Days of poor physical health in the past 30 (0-30)",
    "Ment_Health_Days": "Days of poor mental health in the past 30 (0-30)",
    "Children": "Number of children in household",
}

# Kept in the file but NOT model features.
NON_FEATURES = {
    "Diabetes_012": "TARGET: 0 = no diabetes (incl. pregnancy-only), 1 = prediabetes, 2 = diabetes",
    "Diabetes_Status": "Raw DIABETE3 (1 yes, 2 pregnancy only, 3 no, 4 prediabetes). Drop before training: it IS the target",
    "Survey_Weight": "_LLCPWT final survey weight (divide by 3 pooled years when summing to a population)",
    "SURVEY_YEAR": "2011 / 2013 / 2015. Drop before training (would leak the year)",
    "State": "FIPS state code. Drop before training (50+ levels, not a research variable)",
    "split": "train / val / test assignment shared by every model (see utils/models/split.py)",
}

EXCLUDED = {
    "Smoker": "SMOKE100 (ever smoked 100+ cigarettes) is almost exactly 'current + former' in Smoker_Status; "
              "keeping both causes collinearity. Smoker_Status is kept.",
    "Urban_Rural": "Built from MSCODE in some years and _URBSTAT in others, which are coded differently, "
                   "so one column mixes two codings. Excluded until verified per year.",
}


def model_features():
    """Final column names of every model feature (everything in final_diabetes.csv except NON_FEATURES)."""
    cols = [s["final"] for s in BINARY.values()] + [s["final"] for s in ORDINAL.values()] + list(NUMERIC)
    for s in NOMINAL.values():
        cols += [f"{s['prefix']}_{g}" for g, _, _ in s["groups"] if g != s["reference"]]
    return cols


def feature_groups(features):
    """Map each ORIGINAL feature to its model column(s): Race -> its dummy columns, others -> themselves."""
    groups, used = {}, set()
    for name, s in NOMINAL.items():
        cols = [f"{s['prefix']}_{g}" for g, _, _ in s["groups"] if g != s["reference"] and f"{s['prefix']}_{g}" in features]
        if cols:
            groups[name] = cols
            used.update(cols)
    for c in features:
        if c not in used:
            groups[c] = [c]
    return groups