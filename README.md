# World Indicators Analysis

A Python and SQLite project that explores how energy use, electricity production, and economic indicators vary across economies. It turns six World Bank CSV exports into a comparable economy–year dataset, generates regional charts, and builds a database for follow-up queries.

![European Pearson correlations across six energy and economic indicators](docs/examples/europe-correlations.png)

## Example findings

Among European economies with data, Denmark had the highest average share of electricity from renewables excluding hydropower, at **71.8%** across 2015–2021. Over the same period, the unweighted mean across reporting European economies rose from **13.0%** to **20.0%**. The SQLite database contains **10,095 observations across 215 economies and territories**.

The [European trend charts](docs/examples/europe-trends.png) show annual means with 95% bootstrap intervals. The [GDP outlier chart](docs/examples/europe-gdp-outliers.png) shows the thresholds used to flag extreme standardized values.

## Run locally

Use Python 3.12. The input snapshot is included, so the analysis can run offline once the dependencies are installed.

```bash
git clone https://github.com/Nebuchedeser/Introduction-to-Big-Data---Final-Project.git world-indicators-analysis
cd world-indicators-analysis
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/analyze.py
python src/build_database.py
```

On Windows PowerShell, create the environment with `py -3.12 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1`.

- [The analysis script](src/analyze.py) writes cleaned indicator CSVs to `outputs/cleaned_data/` and charts to `outputs/graphs/`. It prints the outlier counts and model loadings.
- [The database script](src/build_database.py) loads the cleaned CSVs into `outputs/world_indicators.sqlite`. It prints regional means, U.S. rolling 10-year averages, and the highest and lowest European averages for non-hydro renewable electricity. The database has separate economy, indicator, and observation tables and uses World Bank indicator codes.
- Both scripts accept `--output-dir PATH`. Use the same path for both commands if you override the default.

## Data

The [raw CSVs](data/raw/) are from the World Bank’s [World Development Indicators](https://datacatalog.worldbank.org/search/dataset/0037712/world-development-indicators) snapshot dated **October 7, 2025**. The files include year columns from 1960 through 2024. Availability varies by economy and indicator. The [source metadata](data/metadata/) records the original definitions, data providers, and economy notes. See the [World Bank dataset terms](https://www.worldbank.org/ext/en/legal/terms-conditions/datasets).

| Indicator | Unit | World Bank series |
| --- | --- | --- |
| GDP | Current US dollars | [NY.GDP.MKTP.CD](https://data.worldbank.org/indicator/NY.GDP.MKTP.CD) |
| Consumer price inflation | Annual percent change | [FP.CPI.TOTL.ZG](https://data.worldbank.org/indicator/FP.CPI.TOTL.ZG) |
| Exports of goods and services | Percent of GDP | [NE.EXP.GNFS.ZS](https://data.worldbank.org/indicator/NE.EXP.GNFS.ZS) |
| Nuclear electricity | Percent of electricity production | [EG.ELC.NUCL.ZS](https://data.worldbank.org/indicator/EG.ELC.NUCL.ZS) |
| Renewable electricity excluding hydropower | Percent of electricity production | [EG.ELC.RNWX.ZS](https://data.worldbank.org/indicator/EG.ELC.RNWX.ZS) |
| Renewable energy consumption | Percent of final energy consumption | [EG.FEC.RNEW.ZS](https://data.worldbank.org/indicator/EG.FEC.RNEW.ZS) |

## Method and interpretation

1. **Prepare the data.** Reshape annual columns into rows, keep economies and territories with recognized ISO alpha-3 codes, and group them by continent. Recognized codes without a continent mapping are retained under `Unknown`.
2. **Inspect outliers.** Apply 1.5×IQR fences to standardized values by continent over each indicator’s latest 10 years. A separate Europe check standardizes within decade-length intervals before applying a pooled fence. The cleaned exports, regional analysis, and SQLite database retain flagged observations.
3. **Explore relationships.** Compare unweighted means for reporting economies and compute pairwise correlations and covariances on matched economy-year observations. The main analysis and database cover 2015–2024. European rankings average each economy’s available annual values and report the number of years observed.
4. **Explore latent patterns.** Non-negative matrix factorization uses scaled economy means and a multiplicative-update solver. PARAFAC decomposes a standardized economy-by-year-by-indicator tensor. The models use zero filling for missing cells, so their patterns are sensitive to missing coverage and the results are exploratory.

Regional means can shift as the set of reporting economies changes. Correlations describe co-movement in the snapshot and cannot establish causation.

Originally developed as a team course project in 2025.
