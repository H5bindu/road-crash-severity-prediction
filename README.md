# 🚗 Predicting Severe Road Collisions in Great Britain

Machine learning project that predicts whether a road collision will be **KSI (someone Killed or Seriously Injured)** and identifies the factors behind severe collisions, using five years of UK Department for Transport data.

**Author:** Himabindu Somapangu, MSc Data Science & Analytics, University of Hertfordshire

---

## 📌 Business problem
Around **1 in 4** police-recorded road collisions in Great Britain is KSI. Road safety teams and local councils have limited budgets, so they need to know **which conditions lead to severe collisions** in order to target speed enforcement, street lighting, road design and safety campaigns.

**Question:** *Using the road, weather, time and vehicle information recorded at the scene, can we predict whether a collision is severe, and which factors matter most?*

## 📂 Data
[DfT Road Safety Data (STATS19)](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data), 2021–2025:

| Table | One row per | Rows |
|---|---|---|
| Collision | collision | 513,801 |
| Vehicle | vehicle | 937,265 |
| Casualty | casualty | 652,821 |

## 🔍 What the data shows
<img src="images/eda_speed_light_hour_road.png" width="750">

<img src="images/risk_factors.png" width="550">

## 🛠️ Approach
1. **Target:** combined Fatal + Serious into **KSI** (24% of collisions), giving an imbalanced binary problem
2. **EDA:** KSI rates by speed limit, lighting, hour, road type, urban/rural and day of week
3. **Feature engineering:** aggregated the vehicle and casualty tables to collision level (motorcycle/cyclist/HGV involved, pedestrian involved, youngest driver age, vehicle left the carriageway, etc.), giving **26 features**
4. **Leakage control:** excluded outcome-related columns (number of casualties, police attendance, adjusted severity)
5. **Time-based split:** trained on **2021–2024**, tested on **2025** (to simulate predicting the future)
6. **Models:** Baseline → Logistic Regression → Gradient Boosting → Random Forest → **Gradient Boosting tuned with RandomizedSearchCV + leave-one-year-out CV** → **ensemble** (average of the best three)
7. **Evaluation:** ROC-AUC, PR-AUC, recall/precision, threshold trade-off, confusion matrix
8. **Explainability:** permutation importance on the test set

## 📊 Results (2025 test set, 101,525 collisions)

| Model | ROC-AUC | PR-AUC | Recall (KSI) | Precision (KSI) |
|---|---|---|---|---|
| Baseline (always "slight") | 0.500 | 0.262 | 0.000 | 0.000 |
| Logistic Regression | 0.680 | 0.425 | 0.635 | 0.372 |
| Random Forest | 0.694 | 0.449 | 0.667 | 0.379 |
| Gradient Boosting | 0.697 | 0.456 | 0.689 | 0.374 |
| Tuned Gradient Boosting | 0.698 | 0.458 | 0.681 | 0.378 |
| **Ensemble (Tuned GB + RF + LogReg)** | **0.700** | **0.456** | **0.671** | **0.382** |

<img src="images/model_comparison.png" width="600">

- The baseline has 74% accuracy but finds **zero** severe collisions, which shows why accuracy is the wrong metric for this problem.
- The ensemble catches **67% of KSI collisions** at a 0.5 threshold, and **85%** at a 0.4 threshold (with more false alarms).
- **Key lesson:** five very different models all reached **ROC-AUC ≈ 0.70**, and tuning added only +0.001. When models agree like this, the limit is the **information in the data**, not the algorithm, so the next gains will come from better features.
- **Data drift:** leave-one-year-out CV gave 0.723, but the 2025 test gave 0.698. The time-based split exposed the drift (caused by reporting changes); a random split would have hidden it.

<img src="images/roc_pr_curves.png" width="750">

## 💡 Key findings
- **Vulnerable road users** (motorcycles, pedestrians and cyclists) are the strongest predictors. Collisions involving a motorcycle are KSI 34% of the time, compared with 22% without one.
- **Speed:** 35% of collisions on 60 mph roads are KSI, compared with 20% on 20 mph roads.
- **Darkness without street lighting:** 35% KSI, compared with 23% in daylight.
- **Night-time (00:00–05:00)** and **rural roads** have higher severity.
- ⚠️ `police_force` is the 2nd most important feature. This probably reflects **differences in how forces record injuries** (CRASH system adoption) rather than real road risk, so it's a data quality issue worth flagging.

<img src="images/feature_importance.png" width="550">

## 🛣️ Recommendations
1. Target **rural, high-speed roads at night** with lighting and speed enforcement
2. Prioritise **vulnerable road user** safety schemes
3. Reduce **run-off-road** severity with barriers and clear verges

## ⚠️ Limitations
- ROC-AUC 0.70 is moderate, because severity also depends on factors that aren't recorded (exact speed, seatbelts, health)
- Some features are only known after a collision, so the model is for **understanding risk factors**, not real-time prediction
- Reporting changes (CRASH) affect the target over time and across police forces
- Feature importance shows association, **not causation**

## 🚀 Next steps
New features (traffic volume, location, local authority) · XGBoost/LightGBM/CatBoost with SHAP · use DfT adjusted-severity columns · map risk by local authority

## 📁 Repository structure
```
├── README.md
├── requirements.txt
├── notebooks/road_collision_severity.ipynb
├── images/          # charts used in this README
└── presentation/    # simple and detailed slide decks
```
*The data files are not included (they are over GitHub's 100 MB limit). Download them from the DfT link above.*

## ▶️ How to run
```bash
pip install pandas numpy scipy scikit-learn matplotlib seaborn
```
Download the three "last 5 years" CSVs from the DfT link above, set `DATA_DIR` in the first code cell, then run `road_collision_severity.ipynb` (the hyperparameter search takes about 8 minutes).
