# Deep Learning for Mortality Forecasting with Climate Covariates

## Overview

This repository contains the research code for weekly mortality forecasting across metropolitan French NUTS2 regions using climate covariates and deep learning.

`main.R` fits a negative-binomial Lee–Carter (NB-LC) baseline and forecasts its period factor (kappa2) over the test period. Neural networks then predict the additive mortality-rate residuals of this baseline from weekly climate covariates, lagged residuals and regional/age information. The adjusted forecasts are compared with the baseline.

The following models are trained and compared:

- **BASELINE:** NB-LC baseline with coherent (Li–Lee type) kappa2 forecast and a structural-break-adjusted drift.
- **MortFCNet:** Network predicting a single residual per region-week (shared across ages), using 2-week sequences and no lagged-mortality features.
- **CNN-LSTM:** Convolutional + LSTM network on 4-week age-aware sequences.
- **GNN-LSTM:** Graph neural network + LSTM using the NUTS2 adjacency matrix, on 4-week sequences.
- **GRU-4wk:** GRU network with the MortFCNet head on 4-week age-aware sequences.
- **CNN-only:** CNN-LSTM architecture without the recurrent layer.
- **LSTM-only:** CNN-LSTM architecture without the CNN block.

## Repository structure

```text
├── main.R
│
├── Functions/
│   ├── Helper.R
│   ├── wLC-NB.R
│   ├── CoherentLCDrift.R
│   └── Models.R
│
├── Data/
│   ├── E-OBS/
│   └── NUTS/
```

`main.R` sources the four files in `Functions/` at startup:

| File | Role (as used in `main.R`) |
|---|---|
| `Functions/Helper.R` | Helper functions for metrics, predictions and data loading (e.g. `read_eobs_files()`, `compute_metrics()`). |
| `Functions/wLC-NB.R` | Lee–Carter model fitting (`fit701M.nb`). |
| `Functions/CoherentLCDrift.R` | Coherent Lee–Carter kappa2 forecast: AR(1) + drift with correlated regional deviations (`forecast_kappa2_coherent`). |
| `Functions/Models.R` | Model definitions (CNN-LSTM, LSTM, GNN, etc.). |

## Requirements

- **R**, with the packages listed at the top of `main.R` (`dplyr`, `sf`, `ncdf4`, `lubridate`, `tidyverse`, `ISOweek`, `ecmwfr`, `httr`, `sp`, `spdep`, `eurostat`, `keras3`, `abind`, `ggplot2`, `forecast`, `data.table`, `ggpubr`, `strucchange`, `foreach`, `doSNOW`, `snow`, `progress`, among others). Missing packages are installed automatically when the script starts.
- **Keras/TensorFlow backend** accessible from R through `keras3`.

Package versions are not pinned; record the R, Keras and TensorFlow versions used for each experiment.

## Input data

`main.R` reads three sets of inputs. The data are not included in this repository (see the data availability statement below).

### 1. Mortality data

The mortality file is loaded with `fread()` from a hard-coded path in Phase 2 of `main.R`:

```r
Df <- fread(file = 'C:/1 My Code/1st Project/Results/INSEE/dedup/Df_nuts2_final.txt')
```

Update this path to point to your copy. The file must contain:

| Variable | Description |
|---|---|
| `ISODate` | Date of the ISO week. |
| `ISOYear` | ISO calendar year. |
| `ISOWeek` | ISO calendar week. |
| `age` | Age (single year or group). |
| `Deaths` | Observed number of deaths. |
| `expo` | Population exposure. |
| `NUTS2_ID` (or `region`) | NUTS2 regional identifier. |

### 2. Climate data

Daily E-OBS files are read by `read_eobs_files()` from:

```text
Data/E-OBS/
```

with `country = "FR"` and `nuts = "NUTS2"`. Six variables are used:

| Code | Climate variable | Weekly aggregation |
|---|---|---|
| `tn` | Daily minimum temperature | Minimum |
| `tg` | Daily mean temperature | Mean |
| `tx` | Daily maximum temperature | Maximum |
| `rr` | Daily precipitation | Sum |
| `hu` | Relative humidity | Mean |
| `fg` | Wind speed | Maximum |

Region `FRM0` is removed. Weeks are Monday-based and restricted to 1990 onwards. Weekly values are standardised by region and week of the year, using the training years only (1990–2014). Infinite values and zero-variance cases are set to 0.

### 3. Geographical data

```text
Data/NUTS/
├── NUTS_RG_20M_2021_3035.shp (with .dbf, .shx, .prj)
└── nuts2_adjacency_FR.rds
```

The shapefile is filtered to French NUTS2 regions (overseas regions removed). The adjacency matrix is subset and ordered to match the regions of the shapefile and is used by the GNN-LSTM.

## Running the analysis

Run from the repository root (the script uses relative paths for `Functions/`, `Data/` and `Results/`):

```bash
Rscript main.R
```

## Method summary

1. **Baseline.** An NB-LC model is fitted on the training weeks (`fit701M.nb`). The national and regional kappa2 are forecast with a coherent decomposition: a common national factor plus mean-reverting AR(1) regional deviations.
2. **Structural breaks.** Breaks in the annual national mean fitted log-mortality are detected with a Bai–Perron-type piecewise linear model, selecting the number of breaks by BIC (up to 5 breaks, minimum segment length of 15% of the sample and at least 4 years). If a break is found, the drift of the national factor is re-estimated on the most recent regime; otherwise the mean historical drift is used.
3. **Residuals.** Additive residuals (observed minus baseline mortality rate) are computed per age, region and week, and centred by age using training-period means.
4. **Features.** Weekly standardised climate variables, three lags of the regional mean residual, three lags of each age-specific residual and a standardised ISO year are used as covariates. MortFCNet does not use lagged residuals, and the GNN-LSTM receives the year through a separate input.
5. **Targets.** Residuals are standardised with training-period statistics (scaling pooled across regions within each age group) and pre-centred.
6. **Training and adjustment.** Each network predicts the standardised residual. The output is converted back to residual units and added to the baseline to give the adjusted forecast.

## Evaluation and outputs

Predicted and observed mortality are compared on the training and test periods using:

- **Mean Absolute Error (MAE)**
- **Mean Squared Error (MSE)**

Both are computed on the log-mortality scale and on the mortality-rate scale. The overall table also records training time and number of epochs.

Per-age and per-region tables report MSE (rate scale for ages; log and rate scales for regions) for each model. Per-age and per-region improvement against the baseline is also computed (difference and percentage improvement), together with a summary of the share of ages and regions improved.

## Reproducibility

1. Clone the repository.
2. Install R, the R packages and a Keras/TensorFlow backend.
3. Obtain the mortality, E-OBS climate and NUTS data.
4. Place the climate and geographical files in `Data/E-OBS/` and `Data/NUTS/`.
5. Update the mortality file path in `main.R`.
6. Run `Rscript main.R` with the desired `MODEL_SEED`.
7. Retrieve the metrics from `Results/seed_runs/`.

## Data and code availability statement

All datasets employed in this study are publicly accessible. Mortality records were sourced from the INSEE ten-year files, which include information on all registered deaths in France since 1970, along with demographic population estimates by department, sex, and five-year age category (<https://www.insee.fr/fr/information/4769950> and <https://www.insee.fr/fr/statistiques/8331297>). Daily climate observations were obtained from the E-OBS database distributed through the Copernicus Climate Data Store (<https://cds.climate.copernicus.eu/datasets/insitu-gridded-observations-europe>). Influenza incidence rates were obtained from the French Sentinelles network, which provides epidemiological surveillance data on influenza activity in France (<https://www.sentiweb.fr/france/en/?page=table&maladie=25>).
