# Transformer-Based Multivariate Time-Series Forecasting with Quantile Regression

### An Informer-Based Comparative Study of Solar and Geomagnetic Activity

**Ting Lu | M.S. in Biostatistics, New York University | 2022–2023**

Supervised by Dr. Hai Shu

![Python](https://img.shields.io/badge/Python-386DA8?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-386DA8?style=flat-square)
![Transformer](https://img.shields.io/badge/Transformer-386DA8?style=flat-square)
![Quantile Regression](https://img.shields.io/badge/Quantile_Regression-386DA8?style=flat-square)
![Time Series](https://img.shields.io/badge/Time_Series-386DA8?style=flat-square)

## 1. Research Overview

This study investigates whether multivariate Transformer-based deep learning models improve forecasting accuracy and uncertainty quantification compared with univariate models.

The research adapts the Informer architecture to jointly model correlated solar and geomagnetic activity indicators and incorporates quantile regression to estimate predictive uncertainty.

**Research Contributions**

- Multivariate time-series modeling of correlated solar activity indicators.
- Transformer-based forecasting with ProbSparse self-attention.
- Quantile regression for predictive uncertainty quantification.
- Comparative evaluation of point prediction accuracy and prediction interval coverage.

## 2. Data & Preprocessing

Three solar and geomagnetic activity indicators were investigated:

| Variable | Description |
|---|---|
| Sunspot Number (SN) | Number of visible sunspots on the solar surface |
| Solar Radio Flux (F10.7) | Solar radio emission at a wavelength of 10.7 cm |
| Ap Geomagnetic Index | Magnitude of geomagnetic disturbances |

- Missing data imputation using spline interpolation.
- Monthly smoothing and temporal sequence construction.
- Training, validation, and testing split of 70%, 20%, and 10%, as reported in the thesis.
- Evaluation period: 2005–2023.

Data source: [SILSO Solar Data](https://www.sidc.be/SILSO/datafiles)

## 3. Model Architecture

The Informer architecture extends the conventional Transformer for efficient time-series forecasting through ProbSparse self-attention and self-attention distilling.

The thesis model incorporates multivariate inputs and quantile regression outputs.

<div align="center">
  <img src="figures/model_architecture.png" width="850">
</div>

### Quantile Regression & Uncertainty Quantification

The model estimates three conditional quantiles using the quantile (pinball) loss function:

$$
L_{\tau}(y,\hat{y}) =
\max\left[\tau(y-\hat{y}),(\tau-1)(y-\hat{y})\right]
$$

- 5th percentile: Lower prediction bound
- 50th percentile: Median prediction
- 95th percentile: Upper prediction bound

The 5th and 95th percentiles define a nominal 90% prediction interval.

### Experimental Configuration

| Parameter | Setting |
|---|---|
| Architecture | Informer |
| Attention | ProbSparse Self-Attention |
| Window Size | 60 |
| Loss Function | Average Quantile Loss |
| Framework | PyTorch 1.9.0 |
| Environment | Python 3.8 |
| GPU | NVIDIA RTX 3090 (24 GB) |

## 4. Experimental Results

### Model Performance

Comparison between multivariate and univariate quantile Informer models on the test set (2005–2023).

| Outcome | Model | RMSE | MAE | Coverage |
|---|---|---:|---:|---:|
| Sunspot Number | Multivariate | **19.14** | **14.25** | **87.61%** |
| | Univariate | 25.90 | 18.76 | 81.19% |
| Solar Radio Flux | Multivariate | **15.42** | **11.17** | **85.32%** |
| | Univariate | 17.78 | 12.94 | 72.47% |
| Ap Index | Multivariate | **2.95** | **2.21** | 63.30% |
| | Univariate | 3.59 | 2.60 | **64.68%** |

### Sunspot Number Prediction

<div align="center">
  <img src="figures/sunspot_prediction.png" width="850">
</div>

### Solar Radio Flux Prediction

<div align="center">
  <img src="figures/solar_flux_prediction.png" width="850">
</div>

### Ap Geomagnetic Index Prediction

<div align="center">
  <img src="figures/ap_index_prediction.png" width="850">
</div>

### Performance Improvement

<div align="center">
  <img src="figures/model_comparison.png" width="650">
</div>

## 5. Conclusion & Limitations

Compared with the univariate model, the multivariate quantile Informer model achieved:

- A 26% reduction in RMSE for sunspot number prediction.
- A 13% reduction in RMSE for solar radio flux prediction.
- An 18% reduction in RMSE for Ap geomagnetic index prediction.
- Improved prediction interval coverage for sunspot number and solar radio flux.

Limitations include computational cost, limited model interpretability, challenging hyperparameter optimization, and insufficient prediction interval coverage for the Ap geomagnetic index.

## 6. Repository Structure

```text
DL-Transformer-Time-Series/
├── code/Informer/       # Informer implementation and forecasting scripts
├── data/                # Solar and geomagnetic datasets
├── trained_models/      # Saved model checkpoint
├── figures/             # Thesis architecture and results
├── requirements.txt
└── README.md
```

**Repository Note:** The results presented above are from the final master's thesis. The currently available code primarily contains the earlier univariate Informer implementation and does not fully reproduce the final multivariate quantile model.

## 7. References & Acknowledgments

- Vaswani et al. (2017). Attention Is All You Need.
- Zhou et al. (2021). Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting.
- A Comparative Study of Non-Deep Learning, Deep Learning, and Ensemble Learning Methods for Sunspot Number Prediction.

This research was conducted at the Department of Biostatistics, New York University, under the supervision of Dr. Hai Shu.
