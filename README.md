# Xbox One Game Sales Analysis

- Dataset: `XboxOne_GameSales.csv` (placed in `Data/`)
- Source: Kaggle / VGChartz Xbox One game sales dataset (https://www.kaggle.com/datasets/sidtwr/videogames-sales-dataset?select=XboxOne_GameSales.csv)
## Findings
Xbox One sales are heavily concentrated in a small set of blockbuster titles, led by Grand Theft Auto V. North America consistently accounts for the largest share of Global sales compared to Europe and Japan. Grouping by genre shows clear differences in both release counts and average Global sales across categories. NumPy normalization highlights strong positive skew, where only a few titles sit far above the mean.

## Limitation
`Year` and `Publisher` each contain 108 missing values, and regional figures represent units sold in millions rather than revenue.

## How to Run
pip install pandas numpy
python analysis.py

- Dataset encoding: `latin1` (`Data/XboxOne_GameSales.csv`, 613 rows, 10 columns).