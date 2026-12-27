Air Quality Classification Using CHAID Decision Trees
================
Gizem Oz
2026-12-27

# 1. Understanding the Dataset

## 1.1. Loading the Dataset

``` r
# Load the CSV file into a data frame and inspect the first six observations.
df <- read.csv("data/air_quality.csv")
head(df)
```

    ##   Temperature Humidity PM2.5 PM10  NO2  SO2   CO Proximity_to_Industrial_Areas
    ## 1        29.8     59.1   5.2 17.9 18.9  9.2 1.72                           6.3
    ## 2        28.3     75.6   2.3 12.2 30.8  9.7 1.64                           6.0
    ## 3        23.1     74.7  26.7 33.8 24.4 12.6 1.63                           5.2
    ## 4        27.1     39.1   6.1  6.3 13.5  5.3 1.15                          11.1
    ## 5        26.5     70.7   6.9 16.0 21.9  5.6 1.01                          12.7
    ## 6        39.4     96.6  14.6 35.5 42.9 17.9 1.82                           3.1
    ##   Population_Density Air.Quality
    ## 1                319    Moderate
    ## 2                611    Moderate
    ## 3                619    Moderate
    ## 4                551        Good
    ## 5                303        Good
    ## 6                674   Hazardous

## 1.2. Examining the Dataset Structure

``` r
# Check the number of rows and columns in the dataset.
dim(df)
```

    ## [1] 5000   10

``` r
names(df)
```

    ##  [1] "Temperature"                   "Humidity"                     
    ##  [3] "PM2.5"                         "PM10"                         
    ##  [5] "NO2"                           "SO2"                          
    ##  [7] "CO"                            "Proximity_to_Industrial_Areas"
    ##  [9] "Population_Density"            "Air.Quality"

``` r
# Examine the data types and sample values of the variables.
str(df)
```

    ## 'data.frame':    5000 obs. of  10 variables:
    ##  $ Temperature                  : num  29.8 28.3 23.1 27.1 26.5 39.4 41.7 31 29.4 33.2 ...
    ##  $ Humidity                     : num  59.1 75.6 74.7 39.1 70.7 96.6 82.5 59.6 93.8 80.5 ...
    ##  $ PM2.5                        : num  5.2 2.3 26.7 6.1 6.9 14.6 1.7 5 10.3 11.1 ...
    ##  $ PM10                         : num  17.9 12.2 33.8 6.3 16 35.5 15.8 16.8 22.7 24.4 ...
    ##  $ NO2                          : num  18.9 30.8 24.4 13.5 21.9 42.9 31.1 24.2 45.1 32 ...
    ##  $ SO2                          : num  9.2 9.7 12.6 5.3 5.6 17.9 12.7 13.6 11.8 15.3 ...
    ##  $ CO                           : num  1.72 1.64 1.63 1.15 1.01 1.82 1.8 1.38 2.03 1.69 ...
    ##  $ Proximity_to_Industrial_Areas: num  6.3 6 5.2 11.1 12.7 3.1 4.6 6.3 5.4 4.9 ...
    ##  $ Population_Density           : int  319 611 619 551 303 674 735 443 486 535 ...
    ##  $ Air.Quality                  : chr  "Moderate" "Moderate" "Moderate" "Good" ...

## 1.3. Separating Numerical and Categorical Variables

``` r
# Identify the unique classes of the target variable.
unique(df$Air.Quality)
```

    ## [1] "Moderate"  "Good"      "Hazardous" "Poor"

``` r
# Count the observations in each air quality class.
table(df$Air.Quality)
```

    ## 
    ##      Good Hazardous  Moderate      Poor 
    ##      2000       500      1500      1000

``` r
# Convert air quality classes into ordered categories from Good to Hazardous.
df$Air.Quality <- factor(
  df$Air.Quality,
  levels = c("Good", "Moderate", "Poor", "Hazardous"),
  ordered = TRUE
)
```

``` r
str(df$Air.Quality)
```

    ##  Ord.factor w/ 4 levels "Good"<"Moderate"<..: 2 2 2 1 1 4 3 2 3 3 ...

``` r
levels(df$Air.Quality)
```

    ## [1] "Good"      "Moderate"  "Poor"      "Hazardous"

``` r
table(df$Air.Quality)
```

    ## 
    ##      Good  Moderate      Poor Hazardous 
    ##      2000      1500      1000       500

``` r
sapply(df, is.numeric)
```

    ##                   Temperature                      Humidity 
    ##                          TRUE                          TRUE 
    ##                         PM2.5                          PM10 
    ##                          TRUE                          TRUE 
    ##                           NO2                           SO2 
    ##                          TRUE                          TRUE 
    ##                            CO Proximity_to_Industrial_Areas 
    ##                          TRUE                          TRUE 
    ##            Population_Density                   Air.Quality 
    ##                          TRUE                         FALSE

``` r
# Select numerical columns to create a separate dataset for statistical analysis.
numeric_df <- df[, sapply(df, is.numeric)]
```

``` r
# Separate categorical columns; drop = FALSE preserves the data frame structure.
categorical_df <- df[, sapply(df, is.factor), drop = FALSE]
```

``` r
dim(numeric_df)
```

    ## [1] 5000    9

``` r
dim(categorical_df)
```

    ## [1] 5000    1

## 1.4. Missing Data Analysis

``` r
# Calculate the total number of missing values in the dataset.
sum(is.na(df))
```

    ## [1] 0

``` r
colSums(is.na(df))
```

    ##                   Temperature                      Humidity 
    ##                             0                             0 
    ##                         PM2.5                          PM10 
    ##                             0                             0 
    ##                           NO2                           SO2 
    ##                             0                             0 
    ##                            CO Proximity_to_Industrial_Areas 
    ##                             0                             0 
    ##            Population_Density                   Air.Quality 
    ##                             0                             0

``` r
# Divide the missing value count in each column by the total number of observations and convert it to a percentage.
colSums(is.na(df)) / nrow(df) * 100
```

    ##                   Temperature                      Humidity 
    ##                             0                             0 
    ##                         PM2.5                          PM10 
    ##                             0                             0 
    ##                           NO2                           SO2 
    ##                             0                             0 
    ##                            CO Proximity_to_Industrial_Areas 
    ##                             0                             0 
    ##            Population_Density                   Air.Quality 
    ##                             0                             0

The missing data analysis revealed no NA values in any variable. The
missing data rate was 0% for all variables. Therefore, no imputation or
observation removal was performed, and all 5,000 observations were
retained.

## 1.5. Descriptive Statistics

``` r
# Examine the central tendency, range, and dispersion of Temperature using summary statistics.
mean(df$Temperature)
```

    ## [1] 30.02902

``` r
min(df$Temperature)
```

    ## [1] 13.4

``` r
max(df$Temperature)
```

    ## [1] 58.6

``` r
sd(df$Temperature)
```

    ## [1] 6.720661

``` r
sapply(numeric_df, mean)
```

    ##                   Temperature                      Humidity 
    ##                     30.029020                     70.056120 
    ##                         PM2.5                          PM10 
    ##                     20.142140                     30.218360 
    ##                           NO2                           SO2 
    ##                     26.412100                     10.014820 
    ##                            CO Proximity_to_Industrial_Areas 
    ##                      1.500354                      8.425400 
    ##            Population_Density 
    ##                    497.423800

``` r
# Calculate the mean, minimum, maximum, and standard deviation for all numerical variables.
descriptive_stats <- data.frame(
  Mean = sapply(numeric_df, mean),
  Min = sapply(numeric_df, min),
  Max = sapply(numeric_df, max),
  SD = sapply(numeric_df, sd)
)
```

``` r
descriptive_stats
```

    ##                                     Mean    Min    Max          SD
    ## Temperature                    30.029020  13.40  58.60   6.7206614
    ## Humidity                       70.056120  36.00 128.10  15.8635767
    ## PM2.5                          20.142140   0.00 295.00  24.5545459
    ## PM10                           30.218360  -0.20 315.80  27.3491994
    ## NO2                            26.412100   7.40  64.90   8.8953564
    ## SO2                            10.014820  -6.20  44.90   6.7503034
    ## CO                              1.500354   0.65   3.72   0.5460267
    ## Proximity_to_Industrial_Areas   8.425400   2.50  25.80   3.6109437
    ## Population_Density            497.423800 188.00 957.00 152.7540839

``` r
round(descriptive_stats, 2)
```

    ##                                 Mean    Min    Max     SD
    ## Temperature                    30.03  13.40  58.60   6.72
    ## Humidity                       70.06  36.00 128.10  15.86
    ## PM2.5                          20.14   0.00 295.00  24.55
    ## PM10                           30.22  -0.20 315.80  27.35
    ## NO2                            26.41   7.40  64.90   8.90
    ## SO2                            10.01  -6.20  44.90   6.75
    ## CO                              1.50   0.65   3.72   0.55
    ## Proximity_to_Industrial_Areas   8.43   2.50  25.80   3.61
    ## Population_Density            497.42 188.00 957.00 152.75

### 1.5.1. Skewness Analysis

``` r
library(e1071)
```

``` r
sapply(numeric_df, skewness, type = 1)
```

    ##                   Temperature                      Humidity 
    ##                     0.7519611                     0.2804438 
    ##                         PM2.5                          PM10 
    ##                     2.8900426                     2.5340543 
    ##                           NO2                           SO2 
    ##                     0.6385910                     1.1664222 
    ##                            CO Proximity_to_Industrial_Areas 
    ##                     0.8788040                     0.4696106 
    ##            Population_Density 
    ##                     0.2041698

``` r
# Calculate moment-based skewness for each numerical variable and add it to the summary table.
descriptive_stats$Skewness <- sapply(
  numeric_df, skewness, type = 1
)

round(descriptive_stats, 2)
```

    ##                                 Mean    Min    Max     SD Skewness
    ## Temperature                    30.03  13.40  58.60   6.72     0.75
    ## Humidity                       70.06  36.00 128.10  15.86     0.28
    ## PM2.5                          20.14   0.00 295.00  24.55     2.89
    ## PM10                           30.22  -0.20 315.80  27.35     2.53
    ## NO2                            26.41   7.40  64.90   8.90     0.64
    ## SO2                            10.01  -6.20  44.90   6.75     1.17
    ## CO                              1.50   0.65   3.72   0.55     0.88
    ## Proximity_to_Industrial_Areas   8.43   2.50  25.80   3.61     0.47
    ## Population_Density            497.42 188.00 957.00 152.75     0.20

The skewness analysis revealed positive skewness in all numerical
variables. PM2.5 (2.89), PM10 (2.53), and SO2 (1.17) exhibit substantial
right skewness. Temperature, NO2, and CO are moderately skewed, whereas
Humidity, Proximity_to_Industrial_Areas, and Population_Density are
considered approximately symmetric. The need for logarithmic
transformation will be assessed after examining the histograms and
boxplots.

## 1.6. Data Visualization

### 1.6.1. Histogram

``` r
# Generate histograms for all nine numerical variables in a 3 x 3 layout using a loop.
# Visually examine distribution shapes and skewness.
par(mfrow = c(3, 3))

for (variable in names(numeric_df)) {
  hist(
    numeric_df[[variable]],
    main = variable,
    xlab = variable,
    ylab = "Frequency",
    col = "skyblue",
    border = "white",
    breaks = 30
  )
}
```

![](chaid_air_quality_analysis_files/figure-gfm/unnamed-chunk-26-1.png)<!-- -->

``` r
par(mfrow = c(1, 1))
```

The histograms show that PM2.5, PM10, and SO2 have distinctly
right-skewed distributions, consistent with the calculated skewness
coefficients. Humidity and Population_Density exhibit relatively
symmetric distributions. Multiple peaks are observed in CO and
Proximity_to_Industrial_Areas, suggesting that the dataset may contain
distinct subgroups. This possibility will be explored through clustering
analysis.

### 1.6.2. Boxplot

``` r
# Use boxplots to examine medians, quartiles, and potential outliers.
# Red points represent potential outlying observations.
par(mfrow = c(3, 3))

for (variable in names(numeric_df)) {
  boxplot(
    numeric_df[[variable]],
    main = variable,
    ylab = variable,
    col = "skyblue",
    border = "steelblue",
    outcol = "red",
    outpch = 19
  )
}
```

![](chaid_air_quality_analysis_files/figure-gfm/unnamed-chunk-27-1.png)<!-- -->

``` r
par(mfrow = c(1, 1))
```

The boxplots reveal numerous potential outliers in the upper tails,
particularly for PM2.5, PM10, and SO2. This finding is consistent with
the histograms and skewness analysis. Because high pollutant
concentrations may provide important information for air quality
assessment, statistical outliers were not automatically removed from the
dataset.

## 1.7. Data Transformations

### 1.7.1. Logarithmic Transformation

``` r
# Apply log(1+x) to PM2.5 without modifying the original measurements.
pm25_log <- log1p(df$PM2.5)
```

``` r
skewness(df$PM2.5, type = 1)
```

    ## [1] 2.890043

``` r
skewness(pm25_log, type = 1)
```

    ## [1] -0.1112725

``` r
# Compare PM2.5 histograms before and after transformation side by side.
par(mfrow = c(1, 2))

hist(
  df$PM2.5,
  main = "Before Log Transformation",
  xlab = "PM2.5",
  col = "skyblue",
  breaks = 30
)

hist(
  pm25_log,
  main = "After Log Transformation",
  xlab = "Log PM2.5",
  col = "lightgreen",
  breaks = 30
)
```

![](chaid_air_quality_analysis_files/figure-gfm/unnamed-chunk-30-1.png)<!-- -->

``` r
par(mfrow = c(1, 1))
```

A log(1+x) transformation was applied to reduce the substantial positive
skewness of PM2.5. The skewness coefficient decreased from 2.8900 to
-0.1113. The histograms indicate that the distribution became more
symmetric after transformation. The original measurements were
preserved, and the transformed values were stored in a separate
variable.

``` r
# Test log(1+x) transformation for PM10 and compare skewness coefficients.
# This operation does not resolve the physical validity of the negative measurement.
pm10_log <- log1p(df$PM10)

skewness(df$PM10, type = 1)
```

    ## [1] 2.534054

``` r
skewness(pm10_log, type = 1)
```

    ## [1] 0.07379897

``` r
# Visualize how the PM10 distribution changes after logarithmic transformation.
par(mfrow = c(1, 2))

hist(
  df$PM10,
  main = "Before Log Transformation",
  xlab = "PM10",
  col = "skyblue",
  breaks = 30
)

hist(
  pm10_log,
  main = "After Log Transformation",
  xlab = "Log PM10",
  col = "lightgreen",
  breaks = 30
)
```

![](chaid_air_quality_analysis_files/figure-gfm/unnamed-chunk-32-1.png)<!-- -->

``` r
par(mfrow = c(1, 1))
```

Applying log(1+x) to PM10 reduced its skewness coefficient from 2.5341
to 0.0738. Comparing the histograms of PM2.5 and PM10 before and after
transformation shows that their substantial positive skewness decreased
considerably and their distributions became approximately symmetric. SO2
was not log-transformed because it contains negative values outside the
domain of log(1+x).

## 1.8. Training and Test Split

``` r
library(caret)
```

    ## Zorunlu paket yükleniyor: ggplot2

    ## 
    ## Attaching package: 'ggplot2'

    ## The following object is masked from 'package:e1071':
    ## 
    ##     element

    ## Zorunlu paket yükleniyor: lattice

``` r
# Set a fixed random seed to ensure reproducible sampling.
set.seed(42)
```

``` r
# Select training row indices through stratified sampling to preserve target class proportions.
train_index <- createDataPartition(
  df$Air.Quality,
  p = 0.8,
  list = FALSE
)
```

``` r
head(train_index)
```

    ##      Resample1
    ## [1,]         1
    ## [2,]         2
    ## [3,]         3
    ## [4,]         4
    ## [5,]         5
    ## [6,]         6

``` r
length(train_index)
```

    ## [1] 4000

``` r
# Use the selected indices for the training set and the remaining indices for the test set.
train_df <- df[train_index, ]

test_df <- df[-train_index, ]
```

``` r
dim(train_df)
```

    ## [1] 4000   10

``` r
dim(test_df)
```

    ## [1] 1000   10

``` r
table(train_df$Air.Quality)
```

    ## 
    ##      Good  Moderate      Poor Hazardous 
    ##      1600      1200       800       400

``` r
table(test_df$Air.Quality)
```

    ## 
    ##      Good  Moderate      Poor Hazardous 
    ##       400       300       200       100

``` r
# Verify the stratified split by comparing class proportions in the training and test sets.
prop.table(table(train_df$Air.Quality)) * 100
```

    ## 
    ##      Good  Moderate      Poor Hazardous 
    ##        40        30        20        10

``` r
prop.table(table(test_df$Air.Quality)) * 100
```

    ## 
    ##      Good  Moderate      Poor Hazardous 
    ##        40        30        20        10

The dataset was divided into 80% training data and 20% test data using
stratified sampling. The training set contains 4,000 observations, and
the test set contains 1,000 observations. Both sets preserve the
original target class proportions (40% Good, 30% Moderate, 20% Poor, and
10% Hazardous).

## 1.9. Standardization

``` r
# Select only numerical predictor variables for standardization.
train_numeric <- train_df[, sapply(train_df, is.numeric)]

test_numeric <- test_df[, sapply(test_df, is.numeric)]
```

``` r
# Apply Z-score standardization to the training data using each column's own mean
# and standard deviation.
train_scaled <- scale(train_numeric)
```

``` r
# Check that the standardized training columns have means approximately equal to zero.
round(colMeans(train_scaled), 4)
```

    ##                   Temperature                      Humidity 
    ##                             0                             0 
    ##                         PM2.5                          PM10 
    ##                             0                             0 
    ##                           NO2                           SO2 
    ##                             0                             0 
    ##                            CO Proximity_to_Industrial_Areas 
    ##                             0                             0 
    ##            Population_Density 
    ##                             0

``` r
# Verify that each standardized training column has a standard deviation of 1.
round(apply(train_scaled, 2, sd), 4)
```

    ##                   Temperature                      Humidity 
    ##                             1                             1 
    ##                         PM2.5                          PM10 
    ##                             1                             1 
    ##                           NO2                           SO2 
    ##                             1                             1 
    ##                            CO Proximity_to_Industrial_Areas 
    ##                             1                             1 
    ##            Population_Density 
    ##                             1

``` r
# Retrieve the training means used for standardization from the matrix attributes.
train_center <- attr(train_scaled, "scaled:center")

train_center
```

    ##                   Temperature                      Humidity 
    ##                     30.007725                     69.956550 
    ##                         PM2.5                          PM10 
    ##                     19.706250                     29.845950 
    ##                           NO2                           SO2 
    ##                     26.393975                     10.008150 
    ##                            CO Proximity_to_Industrial_Areas 
    ##                      1.498822                      8.405150 
    ##            Population_Density 
    ##                    497.368750

``` r
# Store the standard deviations calculated from the training data.
train_sd <- attr(train_scaled, "scaled:scale")

train_sd
```

    ##                   Temperature                      Humidity 
    ##                     6.7159596                    15.9253415 
    ##                         PM2.5                          PM10 
    ##                    23.8727014                    26.6508472 
    ##                           NO2                           SO2 
    ##                     8.9095217                     6.7069974 
    ##                            CO Proximity_to_Industrial_Areas 
    ##                     0.5410464                     3.6043642 
    ##            Population_Density 
    ##                   152.0191262

``` r
# Transform the test data using the training means and standard deviations.
# This avoids learning new scaling parameters from the test data.
test_scaled <- scale(
  test_numeric,
  center = train_center,
  scale = train_sd
)
```

``` r
# Examine the test means and standard deviations after transformation; they do not need
# to equal exactly 0 and 1, respectively.
round(colMeans(test_scaled), 4)
```

    ##                   Temperature                      Humidity 
    ##                        0.0159                        0.0313 
    ##                         PM2.5                          PM10 
    ##                        0.0913                        0.0699 
    ##                           NO2                           SO2 
    ##                        0.0102                        0.0050 
    ##                            CO Proximity_to_Industrial_Areas 
    ##                        0.0142                        0.0281 
    ##            Population_Density 
    ##                        0.0018

``` r
round(apply(test_scaled, 2, sd), 4)
```

    ##                   Temperature                      Humidity 
    ##                        1.0039                        0.9806 
    ##                         PM2.5                          PM10 
    ##                        1.1332                        1.1237 
    ##                           NO2                           SO2 
    ##                        0.9925                        1.0324 
    ##                            CO Proximity_to_Industrial_Areas 
    ##                        1.0457                        1.0093 
    ##            Population_Density 
    ##                        1.0245

``` r
dim(train_scaled)
```

    ## [1] 4000    9

``` r
dim(test_scaled)
```

    ## [1] 1000    9

Z-score standardization was applied to reduce the effect of differences
in numerical variable scales on distance-based algorithms. The means and
standard deviations were calculated exclusively from the training set,
and the same parameters were used to transform the test set. This
prevented data leakage during standardization. The standardized training
variables were verified to have means approximately equal to 0 and
standard deviations equal to 1.

# 2. CHAID Modeling

## 2.1. Categorization Based on Scientific Thresholds

``` r
# Prepare separate data copies for CHAID while preserving the original measurements.
train_chaid <- train_df
test_chaid <- test_df
```

``` r
# Divide PM2.5 measurements into ordered modeling categories using thresholds of 15 and 37.5
# selected from WHO reference values.
train_chaid$PM2.5 <- cut(
  train_df$PM2.5,
  breaks = c(0, 15, 37.5, Inf),
  labels = c("Low", "Medium", "High"),
  include.lowest = TRUE,
  ordered_result = TRUE
)
```

``` r
table(train_chaid$PM2.5)
```

    ## 
    ##    Low Medium   High 
    ##   2337   1066    597

``` r
str(train_chaid$PM2.5)
```

    ##  Ord.factor w/ 3 levels "Low"<"Medium"<..: 1 1 2 1 1 1 1 1 1 1 ...

``` r
sum(is.na(train_chaid$PM2.5))
```

    ## [1] 0

``` r
table(
  train_chaid$PM2.5,
  train_chaid$Air.Quality
)
```

    ##         
    ##          Good Moderate Poor Hazardous
    ##   Low    1223      650  338       126
    ##   Medium  347      359  243       117
    ##   High     30      191  219       157

``` r
# Create a contingency table to examine the relationship between PM2.5 categories and target classes.
pm25_table <- table(
  train_chaid$PM2.5,
  train_chaid$Air.Quality
)
```

``` r
# Calculate air quality class percentages within each PM2.5 category.
round(prop.table(pm25_table, margin = 1) * 100, 2)
```

    ##         
    ##           Good Moderate  Poor Hazardous
    ##   Low    52.33    27.81 14.46      5.39
    ##   Medium 32.55    33.68 22.80     10.98
    ##   High    5.03    31.99 36.68     26.30

``` r
# Use Pearson's chi-square test to examine the independence of PM2.5 categories and air quality classes.
pm25_chi <- chisq.test(pm25_table)

pm25_chi
```

    ## 
    ##  Pearson's Chi-squared test
    ## 
    ## data:  pm25_table
    ## X-squared = 627.83, df = 6, p-value < 2.2e-16

``` r
# Display the expected cell frequencies under the null hypothesis of independence.
pm25_chi$expected
```

    ##         
    ##           Good Moderate  Poor Hazardous
    ##   Low    934.8    701.1 467.4     233.7
    ##   Medium 426.4    319.8 213.2     106.6
    ##   High   238.8    179.1 119.4      59.7

The relationship between PM2.5 categories and air quality classes was
examined using Pearson’s chi-square test of independence. The chi-square
statistic was 627.83, with 6 degrees of freedom and a p-value below 2.2
× 10⁻¹⁶. At the 5% significance level, the null hypothesis was rejected,
indicating a statistically significant association between the two
variables.

``` r
# Categorize PM10 using reference thresholds of 45 and 75; retain negative measurements as Invalid.
train_chaid$PM10 <- cut(
  train_df$PM10,
  breaks = c(-Inf, 0, 45, 75, Inf),
  labels = c("Invalid", "Low", "Medium", "High"),
  right = FALSE
)
```

``` r
table(train_chaid$PM10)
```

    ## 
    ## Invalid     Low  Medium    High 
    ##       1    3241     500     258

``` r
sum(is.na(train_chaid$PM10))
```

    ## [1] 0

``` r
# Convert NO2 measurements into ordered categories using reference thresholds of 25 and 50.
train_chaid$NO2 <- cut(
  train_df$NO2,
  breaks = c(0, 25, 50, Inf),
  labels = c("Low", "Medium", "High"),
  include.lowest = TRUE,
  ordered_result = TRUE
)
```

``` r
# Initially test the reference threshold of 40 for SO2. Keep negative measurements in a separate category.
train_chaid$SO2 <- cut(
  train_df$SO2,
  breaks = c(-Inf, 0, 40, Inf),
  labels = c("Invalid", "Low", "High"),
  right = FALSE
)
```

``` r
# Calculate the one-third and two-thirds quantiles of CO using the training data.
co_breaks <- quantile(
  train_df$CO,
  probs = c(1/3, 2/3)
)

co_breaks
```

    ## 33.33333% 66.66667% 
    ##      1.09      1.68

``` r
# Divide CO measurements into three approximately balanced categories using training-derived thresholds.
train_chaid$CO <- cut(
  train_df$CO,
  breaks = c(-Inf, co_breaks, Inf),
  labels = c("Low", "Medium", "High"),
  ordered_result = TRUE
)
```

``` r
# Compare observation counts across NO2, SO2, and CO categories.
lapply(
  train_chaid[, c("NO2", "SO2", "CO")],
  table
)
```

    ## $NO2
    ## 
    ##    Low Medium   High 
    ##   1966   1982     52 
    ## 
    ## $SO2
    ## 
    ## Invalid     Low    High 
    ##      22    3975       3 
    ## 
    ## $CO
    ## 
    ##    Low Medium   High 
    ##   1352   1326   1322

``` r
colSums(is.na(train_chaid))
```

    ##                   Temperature                      Humidity 
    ##                             0                             0 
    ##                         PM2.5                          PM10 
    ##                             0                             0 
    ##                           NO2                           SO2 
    ##                             0                             0 
    ##                            CO Proximity_to_Industrial_Areas 
    ##                             0                             0 
    ##            Population_Density                   Air.Quality 
    ##                             0                             0

``` r
# Use only nonnegative SO2 measurements to calculate thresholds;
# no rows are removed from the original dataset.
so2_valid <- train_df$SO2[train_df$SO2 >= 0]
```

``` r
length(so2_valid)
```

    ## [1] 3978

``` r
# Because the initial SO2 thresholds produced highly imbalanced groups, calculate new quantile
# thresholds from valid measurements.
so2_breaks <- quantile(
  so2_valid,
  probs = c(1/3, 2/3)
)

so2_breaks
```

    ## 33.33333% 66.66667% 
    ##       6.0      11.5

``` r
# Divide SO2 into three valid categories using the new thresholds; retain negative measurements as Invalid.
train_chaid$SO2 <- cut(
  train_df$SO2,
  breaks = c(-Inf, 0, so2_breaks, Inf),
  labels = c("Invalid", "Low", "Medium", "High"),
  right = FALSE
)
```

``` r
table(train_chaid$SO2)
```

    ## 
    ## Invalid     Low  Medium    High 
    ##      22    1317    1324    1337

``` r
sum(is.na(train_chaid$SO2))
```

    ## [1] 0

``` r
# Divide Temperature into ordered categories using modeling thresholds of 20 and 35 degrees.
train_chaid$Temperature <- cut(
  train_df$Temperature,
  breaks = c(-Inf, 20, 35, Inf),
  labels = c("Low", "Medium", "High"),
  ordered_result = TRUE
)
```

``` r
# Divide Humidity measurements into the selected modeling intervals.
# Measurements above the usual relative humidity range are kept separately.
train_chaid$Humidity <- cut(
  train_df$Humidity,
  breaks = c(-Inf, 0, 50, 80, 100, Inf),
  labels = c("Invalid_Low", "Low", "Medium",
             "High", "Invalid_High")
)
```

``` r
# Calculate thresholds for proximity to industrial areas using training data quantiles only.
proximity_breaks <- quantile(
  train_df$Proximity_to_Industrial_Areas,
  probs = c(1/3, 2/3)
)

proximity_breaks
```

    ## 33.33333% 66.66667% 
    ##       5.9      10.5

``` r
# Convert proximity measurements into ordered categories: Near, Medium, and Far.
train_chaid$Proximity_to_Industrial_Areas <- cut(
  train_df$Proximity_to_Industrial_Areas,
  breaks = c(-Inf, proximity_breaks, Inf),
  labels = c("Near", "Medium", "Far"),
  ordered_result = TRUE
)
```

``` r
# Determine two quantile thresholds for population density using the training data.
population_breaks <- quantile(
  train_df$Population_Density,
  probs = c(1/3, 2/3)
)

population_breaks
```

    ## 33.33333% 66.66667% 
    ##       422       565

``` r
# Divide population density into three approximately equal-sized categories using the calculated thresholds.
train_chaid$Population_Density <- cut(
  train_df$Population_Density,
  breaks = c(-Inf, population_breaks, Inf),
  labels = c("Low", "Medium", "High"),
  ordered_result = TRUE
)
```

``` r
# Check the frequency distributions of all categorical variables.
lapply(train_chaid, table)
```

    ## $Temperature
    ## 
    ##    Low Medium   High 
    ##    122   3040    838 
    ## 
    ## $Humidity
    ## 
    ##  Invalid_Low          Low       Medium         High Invalid_High 
    ##            0          451         2528          865          156 
    ## 
    ## $PM2.5
    ## 
    ##    Low Medium   High 
    ##   2337   1066    597 
    ## 
    ## $PM10
    ## 
    ## Invalid     Low  Medium    High 
    ##       1    3241     500     258 
    ## 
    ## $NO2
    ## 
    ##    Low Medium   High 
    ##   1966   1982     52 
    ## 
    ## $SO2
    ## 
    ## Invalid     Low  Medium    High 
    ##      22    1317    1324    1337 
    ## 
    ## $CO
    ## 
    ##    Low Medium   High 
    ##   1352   1326   1322 
    ## 
    ## $Proximity_to_Industrial_Areas
    ## 
    ##   Near Medium    Far 
    ##   1363   1346   1291 
    ## 
    ## $Population_Density
    ## 
    ##    Low Medium   High 
    ##   1335   1340   1325 
    ## 
    ## $Air.Quality
    ## 
    ##      Good  Moderate      Poor Hazardous 
    ##      1600      1200       800       400

``` r
str(train_chaid)
```

    ## 'data.frame':    4000 obs. of  10 variables:
    ##  $ Temperature                  : Ord.factor w/ 3 levels "Low"<"Medium"<..: 2 2 2 2 2 3 2 2 2 2 ...
    ##  $ Humidity                     : Factor w/ 5 levels "Invalid_Low",..: 3 3 3 2 3 4 3 4 3 3 ...
    ##  $ PM2.5                        : Ord.factor w/ 3 levels "Low"<"Medium"<..: 1 1 2 1 1 1 1 1 1 1 ...
    ##  $ PM10                         : Factor w/ 4 levels "Invalid","Low",..: 2 2 2 2 2 2 2 2 2 2 ...
    ##  $ NO2                          : Ord.factor w/ 3 levels "Low"<"Medium"<..: 1 2 1 1 1 2 1 2 1 1 ...
    ##  $ SO2                          : Factor w/ 4 levels "Invalid","Low",..: 3 3 4 2 2 4 4 4 2 4 ...
    ##  $ CO                           : Ord.factor w/ 3 levels "Low"<"Medium"<..: 3 2 2 2 1 3 2 3 1 2 ...
    ##  $ Proximity_to_Industrial_Areas: Ord.factor w/ 3 levels "Near"<"Medium"<..: 2 2 1 3 3 1 2 1 3 1 ...
    ##  $ Population_Density           : Ord.factor w/ 3 levels "Low"<"Medium"<..: 1 3 3 2 1 3 2 2 2 2 ...
    ##  $ Air.Quality                  : Ord.factor w/ 4 levels "Good"<"Moderate"<..: 2 2 2 1 1 4 2 3 1 2 ...

``` r
colSums(is.na(train_chaid))
```

    ##                   Temperature                      Humidity 
    ##                             0                             0 
    ##                         PM2.5                          PM10 
    ##                             0                             0 
    ##                           NO2                           SO2 
    ##                             0                             0 
    ##                            CO Proximity_to_Industrial_Areas 
    ##                             0                             0 
    ##            Population_Density                   Air.Quality 
    ##                             0                             0

## 2.4. Categorizing the Test Data

``` r
test_chaid <- test_df
```

``` r
# Apply the same reference thresholds used in training for PM2.5, PM10, and NO2 to the test data.
test_chaid$PM2.5 <- cut(
  test_df$PM2.5,
  breaks = c(0, 15, 37.5, Inf),
  labels = c("Low", "Medium", "High"),
  include.lowest = TRUE,
  ordered_result = TRUE
)

test_chaid$PM10 <- cut(
  test_df$PM10,
  breaks = c(-Inf, 0, 45, 75, Inf),
  labels = c("Invalid", "Low", "Medium", "High"),
  right = FALSE
)

test_chaid$NO2 <- cut(
  test_df$NO2,
  breaks = c(0, 25, 50, Inf),
  labels = c("Low", "Medium", "High"),
  include.lowest = TRUE,
  ordered_result = TRUE
)
```

``` r
# Preserve the training category boundaries for Temperature and Humidity in the test data.
test_chaid$Temperature <- cut(
  test_df$Temperature,
  breaks = c(-Inf, 20, 35, Inf),
  labels = c("Low", "Medium", "High"),
  ordered_result = TRUE
)

test_chaid$Humidity <- cut(
  test_df$Humidity,
  breaks = c(-Inf, 0, 50, 80, 100, Inf),
  labels = c("Invalid_Low", "Low", "Medium",
             "High", "Invalid_High")
)
```

``` r
# Use training-derived quantile thresholds for SO2, CO, proximity, and population density.
# Do not learn new thresholds from the test data.
test_chaid$SO2 <- cut(
  test_df$SO2,
  breaks = c(-Inf, 0, so2_breaks, Inf),
  labels = c("Invalid", "Low", "Medium", "High"),
  right = FALSE
)

test_chaid$CO <- cut(
  test_df$CO,
  breaks = c(-Inf, co_breaks, Inf),
  labels = c("Low", "Medium", "High"),
  ordered_result = TRUE
)

test_chaid$Proximity_to_Industrial_Areas <- cut(
  test_df$Proximity_to_Industrial_Areas,
  breaks = c(-Inf, proximity_breaks, Inf),
  labels = c("Near", "Medium", "Far"),
  ordered_result = TRUE
)

test_chaid$Population_Density <- cut(
  test_df$Population_Density,
  breaks = c(-Inf, population_breaks, Inf),
  labels = c("Low", "Medium", "High"),
  ordered_result = TRUE
)
```

``` r
dim(test_chaid)
```

    ## [1] 1000   10

``` r
str(test_chaid)
```

    ## 'data.frame':    1000 obs. of  10 variables:
    ##  $ Temperature                  : Ord.factor w/ 3 levels "Low"<"Medium"<..: 3 2 2 3 3 1 2 1 3 2 ...
    ##  $ Humidity                     : Factor w/ 5 levels "Invalid_Low",..: 4 4 3 4 4 3 3 3 3 3 ...
    ##  $ PM2.5                        : Ord.factor w/ 3 levels "Low"<"Medium"<..: 1 1 1 2 2 1 3 1 3 1 ...
    ##  $ PM10                         : Factor w/ 4 levels "Invalid","Low",..: 2 2 2 3 3 2 4 2 3 2 ...
    ##  $ NO2                          : Ord.factor w/ 3 levels "Low"<"Medium"<..: 2 2 1 2 2 1 2 1 2 1 ...
    ##  $ SO2                          : Factor w/ 4 levels "Invalid","Low",..: 4 4 2 4 4 2 4 3 4 2 ...
    ##  $ CO                           : Ord.factor w/ 3 levels "Low"<"Medium"<..: 3 3 1 3 3 1 3 1 3 2 ...
    ##  $ Proximity_to_Industrial_Areas: Ord.factor w/ 3 levels "Near"<"Medium"<..: 1 1 3 1 1 3 2 3 1 3 ...
    ##  $ Population_Density           : Ord.factor w/ 3 levels "Low"<"Medium"<..: 3 2 1 2 2 2 3 1 3 1 ...
    ##  $ Air.Quality                  : Ord.factor w/ 4 levels "Good"<"Moderate"<..: 3 3 1 3 4 1 3 1 4 1 ...

``` r
colSums(is.na(test_chaid))
```

    ##                   Temperature                      Humidity 
    ##                             0                             0 
    ##                         PM2.5                          PM10 
    ##                             0                             0 
    ##                           NO2                           SO2 
    ##                             0                             0 
    ##                            CO Proximity_to_Industrial_Areas 
    ##                             0                             0 
    ##            Population_Density                   Air.Quality 
    ##                             0                             0

``` r
lapply(test_chaid, table)
```

    ## $Temperature
    ## 
    ##    Low Medium   High 
    ##     36    745    219 
    ## 
    ## $Humidity
    ## 
    ##  Invalid_Low          Low       Medium         High Invalid_High 
    ##            0          110          628          223           39 
    ## 
    ## $PM2.5
    ## 
    ##    Low Medium   High 
    ##    554    280    166 
    ## 
    ## $PM10
    ## 
    ## Invalid     Low  Medium    High 
    ##       0     792     121      87 
    ## 
    ## $NO2
    ## 
    ##    Low Medium   High 
    ##    484    504     12 
    ## 
    ## $SO2
    ## 
    ## Invalid     Low  Medium    High 
    ##       8     336     336     320 
    ## 
    ## $CO
    ## 
    ##    Low Medium   High 
    ##    344    335    321 
    ## 
    ## $Proximity_to_Industrial_Areas
    ## 
    ##   Near Medium    Far 
    ##    336    334    330 
    ## 
    ## $Population_Density
    ## 
    ##    Low Medium   High 
    ##    334    307    359 
    ## 
    ## $Air.Quality
    ## 
    ##      Good  Moderate      Poor Hazardous 
    ##       400       300       200       100

## 2.5. Final Pre-Modeling Checks

``` r
# Remove unused factor levels from the training data.
train_chaid <- droplevels(train_chaid)
```

``` r
# Match the test factor levels and ordered status to those of the training data.
for (variable in names(train_chaid)) {
  test_chaid[[variable]] <- factor(
    test_chaid[[variable]],
    levels = levels(train_chaid[[variable]]),
    ordered = is.ordered(train_chaid[[variable]])
  )
}
```

``` r
# Verify that category definitions are identical in the training and test sets.
identical(
  lapply(train_chaid, levels),
  lapply(test_chaid, levels)
)
```

    ## [1] TRUE

``` r
# Check whether aligning the categories introduced any new missing values.
colSums(is.na(train_chaid))
```

    ##                   Temperature                      Humidity 
    ##                             0                             0 
    ##                         PM2.5                          PM10 
    ##                             0                             0 
    ##                           NO2                           SO2 
    ##                             0                             0 
    ##                            CO Proximity_to_Industrial_Areas 
    ##                             0                             0 
    ##            Population_Density                   Air.Quality 
    ##                             0                             0

``` r
colSums(is.na(test_chaid))
```

    ##                   Temperature                      Humidity 
    ##                             0                             0 
    ##                         PM2.5                          PM10 
    ##                             0                             0 
    ##                           NO2                           SO2 
    ##                             0                             0 
    ##                            CO Proximity_to_Industrial_Areas 
    ##                             0                             0 
    ##            Population_Density                   Air.Quality 
    ##                             0                             0

## 2.6. Building the CHAID Model

``` r
library(CHAID)
```

    ## Zorunlu paket yükleniyor: partykit

    ## Zorunlu paket yükleniyor: grid

    ## Zorunlu paket yükleniyor: libcoin

    ## Zorunlu paket yükleniyor: mvtnorm

``` r
# Set baseline CHAID hyperparameters for category merging and splitting significance thresholds
# and tree size controls.
chaid_params <- chaid_control(
  alpha2 = 0.05,
  alpha3 = -1,
  alpha4 = 0.05,
  minsplit = 100,
  minbucket = 50,
  maxheight = 3
)
```

``` r
# Train the CHAID model exclusively on the training data.
# The dot notation includes all variables other than the target as predictors.
chaid_model <- chaid(
  Air.Quality ~ .,
  data = train_chaid,
  control = chaid_params
)
```

``` r
# Examine the learned decision rules, node sizes, and training error rates.
print(chaid_model)
```

    ## 
    ## Model formula:
    ## Air.Quality ~ Temperature + Humidity + PM2.5 + PM10 + NO2 + SO2 + 
    ##     CO + Proximity_to_Industrial_Areas + Population_Density
    ## 
    ## Fitted party:
    ## [1] root
    ## |   [2] CO in Low
    ## |   |   [3] NO2 in Low
    ## |   |   |   [4] PM10 in Invalid, Low: Good (n = 1133, err = 0.4%)
    ## |   |   |   [5] PM10 in Medium, High: Good (n = 19, err = 10.5%)
    ## |   |   [6] NO2 in Medium, High
    ## |   |   |   [7] SO2 in Invalid, Medium: Good (n = 89, err = 15.7%)
    ## |   |   |   [8] SO2 in Low: Good (n = 105, err = 2.9%)
    ## |   |   |   [9] SO2 in High: Poor (n = 6, err = 33.3%)
    ## |   [10] CO in Medium
    ## |   |   [11] Proximity_to_Industrial_Areas in Near
    ## |   |   |   [12] Humidity in Low, Medium: Moderate (n = 291, err = 12.0%)
    ## |   |   |   [13] Humidity in High: Moderate (n = 128, err = 27.3%)
    ## |   |   |   [14] Humidity in Invalid_High: Poor (n = 8, err = 0.0%)
    ## |   |   [15] Proximity_to_Industrial_Areas in Medium
    ## |   |   |   [16] SO2 in Invalid, Medium: Moderate (n = 313, err = 10.2%)
    ## |   |   |   [17] SO2 in Low: Moderate (n = 129, err = 37.2%)
    ## |   |   |   [18] SO2 in High: Moderate (n = 200, err = 10.5%)
    ## |   |   [19] Proximity_to_Industrial_Areas in Far
    ## |   |   |   [20] SO2 in Invalid, Low: Good (n = 150, err = 8.0%)
    ## |   |   |   [21] SO2 in Medium: Good (n = 89, err = 27.0%)
    ## |   |   |   [22] SO2 in High: Moderate (n = 18, err = 0.0%)
    ## |   [23] CO in High
    ## |   |   [24] NO2 in Low
    ## |   |   |   [25] Temperature in Low, Medium: Moderate (n = 135, err = 33.3%)
    ## |   |   |   [26] Temperature in High: Poor (n = 44, err = 27.3%)
    ## |   |   [27] NO2 in Medium
    ## |   |   |   [28] Temperature in Low, Medium: Poor (n = 498, err = 38.2%)
    ## |   |   |   [29] Temperature in High: Poor (n = 593, err = 47.9%)
    ## |   |   [30] NO2 in High: Hazardous (n = 52, err = 1.9%)
    ## 
    ## Number of inner nodes:    11
    ## Number of terminal nodes: 19

## 2.8. Visualizing the CHAID Decision Tree

``` r
# Visualize the branches of the trained decision tree and class distributions in its leaves.
plot(chaid_model)
```

![](chaid_air_quality_analysis_files/figure-gfm/unnamed-chunk-98-1.png)<!-- -->
\## 2.9. Identifying Important Variables

``` r
# Retrieve all tree node IDs using terminal = FALSE.
inner_nodes <- nodeids(
  chaid_model,
  terminal = FALSE
)

inner_nodes
```

    ##  [1]  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25
    ## [26] 26 27 28 29 30

``` r
# Retrieve only terminal (leaf) node IDs.
terminal_nodes <- nodeids(
  chaid_model,
  terminal = TRUE
)
```

``` r
# Identify internal split nodes by excluding leaf nodes from all nodes.
inner_nodes <- setdiff(
  inner_nodes,
  terminal_nodes
)

inner_nodes
```

    ##  [1]  1  2  3  6 10 11 15 19 23 24 27

``` r
length(inner_nodes)
```

    ## [1] 11

``` r
# Retrieve the predictor index from the split information of each internal node.
split_ids <- nodeapply(
  chaid_model,
  ids = inner_nodes,
  FUN = function(node) {
    varid_split(split_node(node))
  }
)

split_ids
```

    ## $`1`
    ## CO 
    ##  7 
    ## 
    ## $`2`
    ## NO2 
    ##   5 
    ## 
    ## $`3`
    ## PM10 
    ##    4 
    ## 
    ## $`6`
    ## SO2 
    ##   6 
    ## 
    ## $`10`
    ## Proximity_to_Industrial_Areas 
    ##                             8 
    ## 
    ## $`11`
    ## Humidity 
    ##        2 
    ## 
    ## $`15`
    ## SO2 
    ##   6 
    ## 
    ## $`19`
    ## SO2 
    ##   6 
    ## 
    ## $`23`
    ## NO2 
    ##   5 
    ## 
    ## $`24`
    ## Temperature 
    ##           1 
    ## 
    ## $`27`
    ## Temperature 
    ##           1

``` r
names(chaid_model$data)
```

    ## [1] "Temperature"                   "Humidity"                     
    ## [3] "PM2.5"                         "PM10"                         
    ## [5] "NO2"                           "SO2"                          
    ## [7] "CO"                            "Proximity_to_Industrial_Areas"
    ## [9] "Population_Density"

``` r
# Map split indices to the model's own column names.
split_variables <- names(chaid_model$data)[
  unlist(split_ids)
]

split_variables
```

    ##  [1] "CO"                            "NO2"                          
    ##  [3] "PM10"                          "SO2"                          
    ##  [5] "Proximity_to_Industrial_Areas" "Humidity"                     
    ##  [7] "SO2"                           "SO2"                          
    ##  [9] "NO2"                           "Temperature"                  
    ## [11] "Temperature"

``` r
# Count how often each variable is used for splitting and sort the counts in descending order.
split_frequency <- sort(
  table(split_variables),
  decreasing = TRUE
)

split_frequency
```

    ## split_variables
    ##                           SO2                           NO2 
    ##                             3                             2 
    ##                   Temperature                            CO 
    ##                             2                             1 
    ##                      Humidity                          PM10 
    ##                             1                             1 
    ## Proximity_to_Industrial_Areas 
    ##                             1

``` r
# Display split frequencies using a horizontal bar chart; this measure does not directly quantify
# contribution to predictive performance.
barplot(
  split_frequency,
  main = "CHAID Split Frequency",
  xlab = "Number of Splits",
  col = "skyblue",
  horiz = TRUE,
  las = 1
)
```

![](chaid_air_quality_analysis_files/figure-gfm/unnamed-chunk-106-1.png)<!-- -->
\## 2.10. Evaluating CHAID Model Performance

### 2.10.1. Prediction on the Test Data

``` r
# Generate class predictions for test observations using the trained model without retraining it.
chaid_predictions <- predict(
  chaid_model,
  newdata = test_chaid,
  type = "response"
)
```

``` r
head(chaid_predictions)
```

    ##    7   10   17   18   31   46 
    ## Poor Poor Good Poor Poor Good 
    ## Levels: Good < Moderate < Poor < Hazardous

``` r
length(chaid_predictions)
```

    ## [1] 1000

``` r
table(chaid_predictions)
```

    ## chaid_predictions
    ##      Good  Moderate      Poor Hazardous 
    ##       402       303       283        12

``` r
# Combine actual and predicted classes in one table for comparison.
prediction_results <- data.frame(
  Actual = test_chaid$Air.Quality,
  Predicted = chaid_predictions
)

head(prediction_results, 10)
```

    ##       Actual Predicted
    ## 7       Poor      Poor
    ## 10      Poor      Poor
    ## 17      Good      Good
    ## 18      Poor      Poor
    ## 31 Hazardous      Poor
    ## 46      Good      Good
    ## 63      Poor      Poor
    ## 66      Good      Good
    ## 68 Hazardous      Poor
    ## 80      Good      Good

### 2.10.3. Confusion Matrix

``` r
library(caret)
```

``` r
# Compare actual and predicted classes to calculate the confusion matrix
# and performance metrics.
chaid_cm <- confusionMatrix(
  data = chaid_predictions,
  reference = test_chaid$Air.Quality,
  mode = "everything"
)
```

``` r
# In the confusion matrix, rows represent predictions and columns represent actual classes.
chaid_cm$table
```

    ##            Reference
    ## Prediction  Good Moderate Poor Hazardous
    ##   Good       383       19    0         0
    ##   Moderate    17      248   36         2
    ##   Poor         0       33  164        86
    ##   Hazardous    0        0    0        12

### 2.10.4. Accuracy

``` r
# Divide the sum of correct predictions on the confusion matrix diagonal by the total observation count.
sum(diag(chaid_cm$table)) / sum(chaid_cm$table)
```

    ## [1] 0.807

### 2.10.5. Precision, Recall, and F1-score

``` r
# Select Precision, Recall, and F1-score for each class.
chaid_metrics <- chaid_cm$byClass[
  , c("Precision", "Recall", "F1")
]

round(chaid_metrics, 4)
```

    ##                  Precision Recall     F1
    ## Class: Good         0.9527 0.9575 0.9551
    ## Class: Moderate     0.8185 0.8267 0.8226
    ## Class: Poor         0.5795 0.8200 0.6791
    ## Class: Hazardous    1.0000 0.1200 0.2143

### 2.10.6. Overall Performance Metrics

``` r
# Give all classes equal weight when calculating the macro average.
macro_metrics <- colMeans(chaid_metrics)

round(macro_metrics, 4)
```

    ## Precision    Recall        F1 
    ##    0.8377    0.6810    0.6678

``` r
# Obtain the actual number of observations in each class from the confusion matrix column sums.
class_support <- colSums(chaid_cm$table)

class_support
```

    ##      Good  Moderate      Poor Hazardous 
    ##       400       300       200       100

``` r
# Use the actual observation count of each class as its weight when calculating weighted averages.
weighted_metrics <- apply(
  chaid_metrics,
  2,
  weighted.mean,
  w = class_support
)

round(weighted_metrics, 4)
```

    ## Precision    Recall        F1 
    ##    0.8425    0.8070    0.7861

``` r
# Combine macro and weighted averages into a single comparison table.
overall_metrics <- rbind(
  Macro = macro_metrics,
  Weighted = weighted_metrics
)

round(overall_metrics, 4)
```

    ##          Precision Recall     F1
    ## Macro       0.8377  0.681 0.6678
    ## Weighted    0.8425  0.807 0.7861

## 2.11. Overall Evaluation of the CHAID Model

The CHAID decision tree model was trained using 4,000 training
observations and evaluated on 1,000 test observations. The resulting
decision tree consists of 11 internal nodes and 19 terminal nodes.

CO was selected as the root splitting variable. SO2 was used in three
different nodes, giving it the highest split frequency. NO2,
Temperature, PM10, Humidity, and Proximity_to_Industrial_Areas also
contributed to the formation of decision rules.

Evaluation on the test data yielded an accuracy of 80.70%. The macro
F1-score was 0.6678, and the weighted F1-score was 0.7861.

Class-level performance evaluation revealed strong performance for the
Good and Moderate classes but a substantial classification problem for
the Hazardous class. Of the 100 Hazardous observations, only 12 were
correctly classified, while 86 were predicted as Poor and 2 as Moderate.

Therefore, overall accuracy alone is not a sufficient performance
indicator. Recall and F1-score must also be considered, particularly
when detecting hazardous air quality conditions.

In conclusion, the CHAID algorithm produced interpretable decision rules
for air quality classification but exhibited limited performance in
identifying minority classes, particularly Hazardous.
