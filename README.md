# Xbox One Game Sales Analysis

- Dataset: `XboxOne_GameSales.csv` (placed in `Data/`)
- Source: Kaggle / VGChartz Xbox One game sales dataset (https://www.kaggle.com/datasets/sidtwr/videogames-sales-dataset?select=XboxOne_GameSales.csv)
## Findings
Xbox One sales are heavily concentrated in a small set of blockbuster titles, led by Grand Theft Auto V. North America consistently accounts for the largest share of Global sales compared to Europe and Japan. Grouping by genre shows clear differences in both release counts and average Global sales across categories. NumPy normalization highlights strong positive skew, where only a few titles sit far above the mean.

## Limitation
Missing values in `Year` and `Publisher` alongside aggregate unit sales (without revenue or platform-patch context) limit direct profit and cross-release comparisons.

## How to Run
```bash
pip install pandas numpy
python analysis.py

- Dataset encoding: `latin1` (`Data/XboxOne_GameSales.csv`, 613 rows, 10 columns).

## Results
The `results/summary.csv` file aggregates global sales (`Global`) by genre using count, mean, and maximum values. The `Global_Z_np` column adds a NumPy-computed z-score for `Global` sales to show how many standard deviations each title sits from the mean

## Notes
Draft notes on genre distributions and outlier titles are being reviewed before finalizing the report.

Edited on GitHub 
