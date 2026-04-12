# -*- coding: utf-8 -*-
"""
Created on Fri Feb 13 11:32:13 2026

@author: bpank
"""

# import packages

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from linearmodels.panel import PanelOLS

# diagram style
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],

    "font.size": 18,
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,

    "axes.spines.top": False,
    "axes.spines.right": False,

    "axes.grid": False,  # we’ll control grid manually
})

FIG_SIZE = (10, 6)

# read data

df = pd.read_excel("data.xlsx", sheet_name = "data")
df_2025 = pd.read_excel("data.xlsx", sheet_name = "2025 - ai")

df = df.rename(columns={"Life expectancy at birth": "life_expectancy", 
                   "Avoidable mortality (death per 100k inhabitants)": "avoidable_mortality", 
                   "Avoidable hospital admission (per 100k inhabitans)": "avoidable_hospital",
                   "Physicians (per 1k inhabitants)": "physicians",
                   "Access to e-health": "e-health",
                   "AI readiness": "ai",
                   "GDP per capita": "gdp",
                   "Health expenditure (% of GDP)": "health_exp",
                   "Population ages 65 and above (% of population)": "pop_65",
                   "Educational attainment, at least completed short-cycle tertiary, population 25+, total (%)": "educ",
                   "Domestic private health expenditure (% of current health expenditure)": "private_health_exp",
                   "Research and development expenditure (% of GDP)": "rnd",
                   "Government Effectiveness: Estimate": "gov_eff" 
                })


# life expectancy at birth
df["life_expectancy"].describe()
df["life_expectancy"].isnull().sum()
df.groupby("Year")["life_expectancy"].describe()


# avoidable mortality
df["avoidable_mortality"].describe()
df["avoidable_mortality"].isnull().sum()
df.groupby("Year")["avoidable_mortality"].describe()

# avoidable hospital admissons
df["avoidable_hospital"].describe()
df["avoidable_hospital"].isnull().sum()
df.groupby("Year")["avoidable_hospital"].describe()

plt.hist(df["avoidable_hospital"], bins=8)

# physicians 
df["physicians"].describe()
df["physicians"].isnull().sum()
df.groupby("Year")["physicians"].describe()

# desi
df["e-health"].describe()
df["e-health"].isnull().sum()
df.groupby("Year")["e-health"].describe()

# ai readiness
df["ai"].describe()
df["ai"].isnull().sum()
df.groupby("Year")["ai"].describe()

df.loc[df["Year"] == 2019, "ai"] = df.loc[df["Year"] == 2019, "ai"] * 10

df.groupby("Year")["ai"].describe()

# gdp
df["gdp"].describe()
df["gdp"].isnull().sum()
df.groupby("Year")["gdp"].describe()

plt.hist(df["gdp"], bins=8)

fig, ax = plt.subplots(figsize=FIG_SIZE)

ax.hist(
    df["gdp"],
    bins=8,
    edgecolor="black",
    linewidth=0.8
)

ax.set_title("Distribution of GDP per Capita (USD)", pad=10)
ax.set_xlabel("GDP per Capita (USD)")
ax.set_ylabel("Frequency")

plt.tight_layout()
plt.show()

df["gdp_log"] = np.log(df["gdp"])

# health expenditure
df["health_exp"].describe()
df["health_exp"].isnull().sum()
df.groupby("Year")["health_exp"].describe()

# population ages 65 and above
df["pop_65"].describe()
df["pop_65"].isnull().sum()
df.groupby("Year")["pop_65"].describe()

# educational attainment
df["educ"].describe()
df["educ"].isnull().sum()
df.groupby("Year")["educ"].describe()

# private health expenditure
df["private_health_exp"].describe()
df["private_health_exp"].isnull().sum()
df.groupby("Year")["private_health_exp"].describe()

# r&d

df["rnd"].describe()
df["rnd"].isnull().sum()
df.groupby("Year")["rnd"].describe()

df = df.sort_values(["Alpha-3 code", "Year"])
df["rnd_lag1"] = df.groupby("Alpha-3 code")["rnd"].shift(1)

df["rnd_lag1"].describe()
df["rnd_lag1"].isnull().sum()
df.groupby("Year")["rnd_lag1"].describe()

# government effectiveness

df["gov_eff"].describe()
df["gov_eff"].isnull().sum()
df.groupby("Year")["gov_eff"].describe()

# sort data

df = df.sort_values(["Alpha-3 code", "Year"])

# define core window: 2019-2023
df_core = df[(df["Year"] >= 2019) & (df["Year"] <= 2023)]

# life expectancy database
df_le = df_core.dropna(subset=[
    "life_expectancy",
    "ai",
    "gdp_log",
    "health_exp",
    "pop_65"
])

# avoidable mortality database -> mortality only available until 2022

df_mort = df_core.dropna(subset=[
    "avoidable_mortality",
    "ai",
    "gdp_log",
    "health_exp",
    "pop_65"
])

# avoidable hospitalization database

df_adm = df_core.dropna(subset=[
    "avoidable_hospital",
    "ai",
    "gdp_log",
    "health_exp",
    "pop_65"
])

# physicians dataset

df_phys = df_core.dropna(subset=[
    "physicians",
    "ai",
    "gdp_log",
    "health_exp",
    "pop_65"
])

# mediation dataset

df_med = df[(df["Year"] >= 2020) & (df["Year"] <= 2023)]

df_med = df_med.dropna(subset=[
    "life_expectancy",  
    "ai",
    "rnd_lag1",
    "gdp_log",
    "health_exp",
    "pop_65"
])

# moderation dataset

df_mod = df_core.dropna(subset=[
    "life_expectancy",
    "ai",
    "gov_eff",
    "gdp_log",
    "health_exp",
    "pop_65"
])

# desi short panel

df_desi = df[(df["Year"] >= 2023) & (df["Year"] <= 2025)]

df_desi = df_desi.dropna(subset=[
    "e-health",
    "ai",
    "gdp_log"
])

# 2025-cross sectional dataset

df_2025

# sample sizes
print("Life expectancy N:", len(df_le))
print("Avoidable mortality N:", len(df_mort))
print("Avoidable hospital admisson N:", len(df_adm))
print("Physicans density N:", len(df_phys))
print("Mediation N:", len(df_med))
print("Moderation N:", len(df_mod))
print("DESI short panel N:", len(df_desi))
print("2025-cross sectional N:", len(df_2025))

# summary statistics

variable_list = ["ai", "life_expectancy", "avoidable_mortality", 
                 "avoidable_hospital", "physicians", 
                 "e-health", "gdp_log", "health_exp", "pop_65", "educ", 
                 "private_health_exp", "rnd_lag1", "gov_eff"]

df_desc = df_core[variable_list].describe()
df_corr = df_core[variable_list].corr()

# ai readiness - movement of the countries

df_core = df_core.copy()
df_core['rank'] = df_core.groupby('Year')['ai'].rank(ascending=False, method='min')

rank_pivot = df_core.pivot(index='Year', columns='Country', values='rank').sort_index()

years = rank_pivot.index
last_year = years.max()

fig, ax = plt.subplots(figsize=FIG_SIZE)

for country in rank_pivot.columns:
    y = rank_pivot[country].where(rank_pivot[country] <= 10)

    if y.notna().sum() == 0:
        continue

    ax.plot(
        years,
        y,
        marker='o',
        linewidth=1.8
    )

    last_idx = y.last_valid_index()
    if last_idx is not None:
        ax.text(
            last_idx + 0.1,
            y.loc[last_idx],
            country,
            va='center',
            fontsize=9
        )

ax.invert_yaxis()
ax.set_ylim(10.5, 0.5)

ax.set_title("AI Readiness – Top 10 Countries by Year", pad=10)
ax.set_xlabel("Year")
ax.set_ylabel("Rank (1 = best)")

ax.grid(True, axis='y', alpha=0.3)
ax.set_xticks(years)

plt.tight_layout()
plt.show()

# calculate vif

vif_vars = df_core[[
    "ai",
    "gdp_log",
    "health_exp",
    "pop_65",
    "educ",
    "private_health_exp",
    "gov_eff",
    "rnd_lag1"
]].dropna()

X = sm.add_constant(vif_vars)

vif_data = pd.DataFrame()
vif_data["Variable"] = X.columns
vif_data["VIF"] = [
    variance_inflation_factor(X.values, i)
    for i in range(X.shape[1])
]

print(vif_data)

# H1

# life expectancy

df_le_model1 = df_le.set_index(["Alpha-3 code", "Year"])

model1_le = PanelOLS(
    df_le_model1["life_expectancy"],
    df_le_model1[["ai"]],
    entity_effects=True,
    time_effects=True
).fit(cov_type="clustered", cluster_entity=True)

print(model1_le.summary)

df_le_model2 = df_le.dropna(subset=[
    "life_expectancy",
    "ai",
    "gdp_log",
    "health_exp",
    "pop_65"
])

df_le_model2 = df_le_model2.set_index(["Alpha-3 code", "Year"])

model2_le = PanelOLS(
    df_le_model2["life_expectancy"],
    df_le_model2[[
        "ai",
        "gdp_log",
        "health_exp",
        "pop_65"
    ]],
    entity_effects=True,
    time_effects=True
).fit(cov_type="clustered", cluster_entity=True)

print(model2_le.summary)

df_le_model3 = df_le.dropna(subset=[
    "life_expectancy",
    "ai",
    "gdp_log",
    "health_exp",
    "pop_65",
    "educ",
    "private_health_exp"
])

df_le_model3 = df_le_model3.set_index(["Alpha-3 code", "Year"])

model3_le = PanelOLS(
    df_le_model3["life_expectancy"],
    df_le_model3[[
        "ai",
        "gdp_log",
        "health_exp",
        "pop_65",
        "educ",
        "private_health_exp"
    ]],
    entity_effects=True,
    time_effects=True
).fit(cov_type="clustered", cluster_entity=True)

print(model3_le.summary)

# avodaible mortality

df_mort_model1 = df_mort.set_index(["Alpha-3 code", "Year"])

model1_mort = PanelOLS(
    df_mort_model1["avoidable_mortality"],
    df_mort_model1[["ai"]],
    entity_effects=True,
    time_effects=True
).fit(cov_type="clustered", cluster_entity=True)

print(model1_mort.summary)

df_mort_model2 = df_mort.dropna(subset=[
    "avoidable_mortality",
    "ai",
    "gdp_log",
    "health_exp",
    "pop_65"
])

df_mort_model2 = df_mort_model2.set_index(["Alpha-3 code", "Year"])

model2_mort = PanelOLS(
    df_mort_model2["avoidable_mortality"],
    df_mort_model2[[
        "ai",
        "gdp_log",
        "health_exp",
        "pop_65"
    ]],
    entity_effects=True,
    time_effects=True
).fit(cov_type="clustered", cluster_entity=True)

print(model2_mort.summary)

df_mort_model3 = df_mort.dropna(subset=[
    "avoidable_mortality",
    "ai",
    "gdp_log",
    "health_exp",
    "pop_65",
    "educ",
    "private_health_exp"
])

df_mort_model3 = df_mort_model3.set_index(["Alpha-3 code", "Year"])

model3_mort = PanelOLS(
    df_mort_model3["avoidable_mortality"],
    df_mort_model3[[
        "ai",
        "gdp_log",
        "health_exp",
        "pop_65",
        "educ",
        "private_health_exp"
    ]],
    entity_effects=True,
    time_effects=True
).fit(cov_type="clustered", cluster_entity=True)

print(model3_mort.summary)

# avodaible hospital

df_adm_model1 = df_adm.set_index(["Alpha-3 code", "Year"])

model1_adm = PanelOLS(
    df_adm_model1["avoidable_hospital"],
    df_adm_model1[["ai"]],
    entity_effects=True,
    time_effects=True
).fit(cov_type="clustered", cluster_entity=True)

print(model1_adm.summary)

df_adm_model2 = df_adm.dropna(subset=[
    "avoidable_hospital",
    "ai",
    "gdp_log",
    "health_exp",
    "pop_65"
])

df_adm_model2 = df_adm_model2.set_index(["Alpha-3 code", "Year"])

model2_adm = PanelOLS(
    df_adm_model2["avoidable_hospital"],
    df_adm_model2[[
        "ai",
        "gdp_log",
        "health_exp",
        "pop_65"
    ]],
    entity_effects=True,
    time_effects=True
).fit(cov_type="clustered", cluster_entity=True)

print(model2_adm.summary)

df_adm_model3 = df_adm.dropna(subset=[
    "avoidable_hospital",
    "ai",
    "gdp_log",
    "health_exp",
    "pop_65",
    "educ",
    "private_health_exp"
])

df_adm_model3 = df_adm_model3.set_index(["Alpha-3 code", "Year"])

model3_adm = PanelOLS(
    df_adm_model3["avoidable_hospital"],
    df_adm_model3[[
        "ai",
        "gdp_log",
        "health_exp",
        "pop_65",
        "educ",
        "private_health_exp"
    ]],
    entity_effects=True,
    time_effects=True
).fit(cov_type="clustered", cluster_entity=True)

print(model3_adm.summary)

df_adm_model4 = df_adm.set_index(["Alpha-3 code", "Year"])

model4_adm = PanelOLS(
    df_adm_model4["avoidable_hospital"],
    df_adm_model4[["educ"]],
    entity_effects=True,
    time_effects=True
).fit(cov_type="clustered", cluster_entity=True)

print(model4_adm.summary)

# physicians

df_phys_model1 = df_phys.set_index(["Alpha-3 code", "Year"])

model1_phys = PanelOLS(
    df_phys_model1["physicians"],
    df_phys_model1[["ai"]],
    entity_effects=True,
    time_effects=True
).fit(cov_type="clustered", cluster_entity=True)

print(model1_phys.summary)

df_phys_model2 = df_phys.dropna(subset=[
    "physicians",
    "ai",
    "gdp_log",
    "health_exp",
    "pop_65"
])

df_phys_model2 = df_phys_model2.set_index(["Alpha-3 code", "Year"])

model2_phys = PanelOLS(
    df_phys_model2["physicians"],
    df_phys_model2[[
        "ai",
        "gdp_log",
        "health_exp",
        "pop_65"
    ]],
    entity_effects=True,
    time_effects=True
).fit(cov_type="clustered", cluster_entity=True)

print(model2_phys.summary)

df_phys_model3 = df_phys.dropna(subset=[
    "physicians",
    "ai",
    "gdp_log",
    "health_exp",
    "pop_65",
    "educ",
    "private_health_exp"
])

df_phys_model3 = df_phys_model3.set_index(["Alpha-3 code", "Year"])

model3_phys = PanelOLS(
    df_phys_model3["physicians"],
    df_phys_model3[[
        "ai",
        "gdp_log",
        "health_exp",
        "pop_65",
        "educ",
        "private_health_exp"
    ]],
    entity_effects=True,
    time_effects=True
).fit(cov_type="clustered", cluster_entity=True)

print(model3_phys.summary)

# H2

# model 1 - r&d

df_med_model1 = df_med.dropna(subset=["rnd_lag1", "ai"])

df_med_model1 = df_med_model1.set_index(["Alpha-3 code", "Year"])

model_h21 = PanelOLS(
    df_med_model1["rnd_lag1"],
    df_med_model1[["ai"]],
    entity_effects=True,
    time_effects=True
).fit(cov_type="clustered", cluster_entity=True)

print(model_h21.summary)

# model 2 - physicians

df_med_model2 = df.dropna(subset=[
    "physicians",
    "rnd_lag1",
    "gdp_log",
    "health_exp",
    "pop_65"
])

df_med_model2 = df_med_model2.set_index(["Alpha-3 code", "Year"])

model_h22 = PanelOLS(
    df_med_model2["physicians"],
    df_med_model2[["rnd_lag1", "gdp_log", "health_exp", "pop_65"]],
    entity_effects=True,
    time_effects=True
).fit(cov_type="clustered", cluster_entity=True)

print(model_h22.summary)

# model 3 - full model

df_med_h23 = df.dropna(subset=[
    "physicians",
    "ai",
    "rnd_lag1",
    "gdp_log",
    "health_exp",
    "pop_65"
])

df_med_h23 = df_med_h23.set_index(["Alpha-3 code", "Year"])

model_h23 = PanelOLS(
    df_med_h23["physicians"],
    df_med_h23[["ai", "rnd_lag1", "gdp_log", "health_exp", "pop_65"]],
    entity_effects=True,
    time_effects=True
).fit(cov_type="clustered", cluster_entity=True)

print(model_h23.summary)

# H3

df["ai_c"] = df["ai"] - df["ai"].mean()
df["gov_c"] = df["gov_eff"] - df["gov_eff"].mean()

df["ai_gov_interaction"] = df["ai_c"] * df["gov_c"]

df_mod = df.dropna(subset=[
    "physicians",
    "ai_c",
    "gov_c",
    "ai_gov_interaction",
    "gdp_log",
    "health_exp",
    "pop_65"
])

df_mod = df_mod.set_index(["Alpha-3 code", "Year"])

model_mod = PanelOLS(
    df_mod["physicians"],
    df_mod[[
        "ai_c",
        "gov_c",
        "ai_gov_interaction",
        "gdp_log",
        "health_exp",
        "pop_65"
    ]],
    entity_effects=True,
    time_effects=True
).fit(cov_type="clustered", cluster_entity=True)

print(model_mod.summary)

# Alternative time window - post covid

df_postcovid = df[df["Year"] >= 2022]

df_post = df_postcovid.dropna(subset=[
    "avoidable_mortality",
    "ai",
    "gdp_log",
    "health_exp",
    "pop_65"
])

df_post = df_post.set_index(["Alpha-3 code","Year"])

model_post = PanelOLS(
    df_post["avoidable_mortality"],
    df_post[["ai","gdp_log","health_exp","pop_65"]],
    entity_effects=True,
    time_effects=True
).fit(cov_type="clustered", cluster_entity=True)

print(model_post.summary)

# standardization of AI readiness

df["ai_z"] = df.groupby("Year")["ai"].transform(
    lambda x: (x - x.mean()) / x.std()
)

df_z = df.dropna(subset=[
    "life_expectancy",
    "ai_z",
    "gdp_log",
    "health_exp",
    "pop_65"
])

df_z = df_z.set_index(["Alpha-3 code","Year"])

model_z = PanelOLS(
    df_z["life_expectancy"],
    df_z[["ai_z","gdp_log","health_exp","pop_65"]],
    entity_effects=True,
    time_effects=True
).fit(cov_type="clustered", cluster_entity=True)

print(model_z.summary)

# desi e-health

df_desi = df.dropna(subset=[
    "e-health",
    "ai"
])

df_desi = df_desi.set_index(["Alpha-3 code","Year"])

model_desi = PanelOLS(
    df_desi["e-health"],
    df_desi[["ai"]],
    entity_effects=True,
    time_effects=True
).fit(cov_type="clustered", cluster_entity=True)

print(model_desi.summary)

# 2025 cross-sectional extension

df_2025_all = pd.merge(df, df_2025, on=["Alpha-3 code", "Year"], how="left")

df_2025_desi = df_2025_all[df_2025_all["Year"] == 2025]

df_2025_desi = df_2025_desi.dropna(subset=[
    "e-health",
    "2025 Pillars - Policy Capacity",
	"2025 Pillars - AI Infrastructure",
	"2025 Pillars - Governance",
	"2025 Pillars - Public Sector Adoption",
	"2025 Pillars - Development & Diffusion",
	"2025 Pillars - Resilience"
])

X_ai_2025 = df_2025_desi[[
    "2025 Pillars - Policy Capacity",
	"2025 Pillars - AI Infrastructure",
	"2025 Pillars - Governance",
	"2025 Pillars - Public Sector Adoption",
	"2025 Pillars - Development & Diffusion",
	"2025 Pillars - Resilience"
]]

X_ai_2025 = sm.add_constant(X_ai_2025)

y_ai_2025 = df_2025_desi["e-health"]

model_ai_2025 = sm.OLS(y_ai_2025, X_ai_2025).fit()

print(model_ai_2025.summary())
