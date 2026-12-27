# Air Quality Classification Using CHAID

An interpretable machine learning project exploring air quality classification using the **Chi-Squared Automatic Interaction Detection (CHAID)** algorithm in R.

## Project Overview

The project analyzes 5,000 air quality observations across four categories: Good, Moderate, Poor, and Hazardous.

The analysis covers:

- Exploratory data analysis and statistical analysis
- Data preprocessing and feature discretization
- CHAID decision tree modeling
- Feature importance through split frequency
- Multiclass classification performance evaluation

## Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 80.70% |
| Macro F1-score | 66.78% |
| Weighted F1-score | 78.61% |

The model demonstrated strong performance in Good and Moderate classes. However, the low recall of the Hazardous class (12%) highlights the limitations of overall accuracy in imbalanced classification problems.

## Technologies

R · R Markdown · CHAID · caret · partykit · e1071

## Full Analysis

[View the complete analysis, code, visualizations, and results](chaid_air_quality_analysis.md)
