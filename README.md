# Data Cleaning & Visualization – Student Performance Dataset

## Objective
Inspect, clean and visualize the Student Performance dataset to understand score distributions and relationships.

## Dataset
- 1,000 rows and 8 columns
- Categorical attributes: gender, race/ethnicity, parental level of education, lunch and test preparation course
- Numeric attributes: math score, reading score and writing score

## Tools
Python, Pandas, Matplotlib and Seaborn.

## Workflow
1. Load the CSV file and inspect the first rows, dimensions, data types and summary information.
2. Check missing values and exact duplicate rows.
3. Apply median imputation to missing numeric values, mode imputation to missing categorical values, and remove exact duplicate rows if present.
4. Detect potential score outliers using the 1.5 × IQR rule. Potential outliers are reported and visualized; they are not automatically deleted.
5. Create a correlation heatmap, score histograms, gender count plot, math-versus-reading scatter plot and score boxplot.
6. Export descriptive statistics, an outlier summary and a concise analysis summary.

## Findings for the supplied dataset
The supplied CSV contains 1,000 rows and 8 columns. It has no missing values and no exact duplicate rows, so the cleaning checks do not change the row count. The score correlations are approximately:
- Mathematics and reading: 0.82
- Mathematics and writing: 0.80
- Reading and writing: 0.95

These are positive associations; correlation alone does not establish causation.

## Folder structure
```text
Data-Cleaning-Visualization-Project/
├── data/
│   └── dataset.csv
├── outputs/
│   ├── correlation_heatmap.png
│   ├── score_distributions.png
│   ├── gender_distribution.png
│   ├── math_vs_reading.png
│   ├── score_boxplot.png
│   ├── outlier_summary.csv
│   ├── score_statistics.csv
│   └── analysis_summary.txt
├── project.py
├── project.ipynb
├── requirements.txt
└── README.md
```

## Run locally
```bash
python -m pip install -r requirements.txt
python project.py
```
The script resolves the dataset path relative to its own location. Generated charts and summaries are saved in `outputs/`.
