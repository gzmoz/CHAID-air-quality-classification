# Air Quality Classification with CHAID

An end-to-end R data science project exploring air quality measurements and building an interpretable CHAID classification tree for four air quality categories.

## Project overview and objectives

This project examines how environmental measurements relate to air quality classes and evaluates whether a CHAID (Chi-squared Automatic Interaction Detection) decision tree can classify those categories with transparent, human-readable decision rules.

The analysis combines exploratory data analysis, train/test data preparation, domain-informed and training-derived discretization, CHAID modeling, and class-level evaluation. The rendered report, including its figures and numerical outputs, is available in [the analysis report](chaid_air_quality_analysis.md).

## Dataset

The analysis uses 5,000 observations with nine numeric predictors and one target column, `Air.Quality`:

- **Environmental measurements:** Temperature, Humidity, PM2.5, PM10, NO2, SO2, and CO
- **Contextual measurements:** Proximity_to_Industrial_Areas and Population_Density
- **Target classes:** Good, Moderate, Poor, and Hazardous

The target distribution is 2,000 Good (40%), 1,500 Moderate (30%), 1,000 Poor (20%), and 500 Hazardous (10%). The report found no missing values. The raw CSV is intentionally not included in this repository because its redistribution license has not been verified. See [Reproducing the analysis](#reproducing-the-analysis) before rendering the source.

## Exploratory data analysis

The report reviews the dataset structure, class frequencies, descriptive statistics, missingness, distributions, and potential outliers. PM2.5 and PM10 have pronounced right-skew, and SO2 is also positively skewed. The boxplots show upper-tail outliers; these observations are retained rather than automatically removed. Exploratory log(1 + x) transformations are evaluated for PM2.5 and PM10, while SO2 is not transformed because it includes negative values.

The report also examines associations between discretized PM2.5 and the target using a Pearson chi-square test.

## Data preprocessing and discretization

- A fixed seed (`42`) and stratified sampling create an 80% training set (4,000 rows) and a 20% test set (1,000 rows).
- Numeric standardization parameters are computed from the training data and applied to the test data. CHAID itself is fit on the discretized categorical predictors.
- CHAID predictor categories use reference cutoffs for selected measurements (including PM2.5, PM10, and NO2) and fixed intervals for Temperature and Humidity.
- Training-set quantiles define categories for CO, valid SO2 measurements, Proximity_to_Industrial_Areas, and Population_Density. The same boundaries are applied to the test set to avoid learning preprocessing thresholds from test observations.
- Negative PM10 and SO2 values are preserved in separate `Invalid` categories. Unusual Humidity values are also retained in distinct categories.

## CHAID decision tree methodology

CHAID uses chi-square tests to merge predictor categories and select statistically useful splits, producing interpretable multiway decision rules. The model predicts the ordered `Air.Quality` target using the discretized predictors and is trained only on the training partition.

The source specifies `alpha2 = 0.05`, `alpha3 = -1`, `alpha4 = 0.05`, `minsplit = 100`, `minbucket = 50`, and `maxheight = 3`. The resulting tree has 11 internal nodes and 19 terminal nodes. CO is the root split; SO2 appears in three split nodes, the highest split frequency in this tree.

## Model evaluation and key findings

The held-out test set contains 400 Good, 300 Moderate, 200 Poor, and 100 Hazardous observations. Reported results:

| Metric | Result |
| --- | ---: |
| Accuracy | 80.70% |
| Macro F1-score | 0.6678 |
| Weighted F1-score | 0.7861 |

Performance varies substantially by class. Recall is 95.75% for Good, 82.67% for Moderate, 82.00% for Poor, and 12.00% for Hazardous. Of the 100 Hazardous test observations, 12 were classified correctly, 86 as Poor, and 2 as Moderate. The result illustrates why accuracy alone is insufficient when classes are imbalanced and missed hazardous cases matter.

## Model limitations

- The Hazardous class is the minority class and has low test recall despite the model's 80.70% overall accuracy.
- A single stratified holdout split provides limited evidence about performance on new locations, periods, or populations; external validation is not reported.
- Discretizing continuous predictors loses within-bin information and makes results dependent on the selected cutoffs and training quantiles.
- The tree is constrained to a maximum height of three. The analysis does not report a hyperparameter search or comparison with alternative models.
- Negative pollutant readings and Humidity values above the usual range are retained in explicit categories. Their measurement validity should be investigated before operational use.
- The source dataset's provenance and redistribution license have not been verified.

## Technologies and R packages

- R and R Markdown (`rmarkdown`, `knitr`) for the analysis source and rendered report
- `CHAID` for decision-tree fitting
- `caret` for stratified partitioning and confusion-matrix metrics
- `e1071` for skewness calculations
- Base R for data handling, statistical summaries, transformations, and visualizations

## Reproducing the analysis

1. Install R and ensure Pandoc is available (it is included with current RStudio installations).
2. Obtain an authorized copy of the dataset. The CSV must have the expected columns and be saved locally as `data/air_quality.csv`. The raw file is ignored by Git and is not distributed here.
3. Install the required packages in R:

   ```r
   install.packages(c("CHAID", "caret", "e1071", "rmarkdown", "knitr"))
   ```

4. From the project root, render the report:

   ```r
   rmarkdown::render("chaid_air_quality_analysis.Rmd")
   ```

The R Markdown source reads `data/air_quality.csv` relative to the project root. Rendering generates `chaid_air_quality_analysis.md` and its `chaid_air_quality_analysis_files/figure-gfm/` images. The checked-in rendered report and figures are preserved for readers who do not have the dataset or an R environment.
