# Air quality data in Python: practice scripts

Short, self-contained Python examples for working with atmospheric and air quality data,
written while learning the tools used in operational air quality modelling.

| Script | What it shows |
| --- | --- |
| `netcdf_lesson1.py` | Creating, opening, exploring, subsetting and plotting a CF-compliant NetCDF dataset with **xarray** (a synthetic hourly NO₂ field over Oslo) |
| `ml_lesson5.py` | **Machine learning bias correction**: a random forest (**scikit-learn**) learns where a model NO₂ forecast goes wrong (cold, calm inversion conditions), evaluated with a time-based train/test split |

## Setup

```bash
conda create -n met python=3.11 -y
conda activate met
conda install -c conda-forge xarray netcdf4 matplotlib pandas scikit-learn -y
```

## Run

```bash
python netcdf_lesson1.py   # writes oslo_no2_practice.nc, prints a summary, shows a time series and a map
python ml_lesson5.py       # prints forecast error before and after ML correction, and feature importances
```

Example output of `ml_lesson5.py`:

```
Error of raw model forecast: 4.58
Error after ML correction:   2.54
```

All data are synthetic, generated inside the scripts.

## Author

Rubinur Khatun, PhD in Physics (radio astronomy), Oslo.
