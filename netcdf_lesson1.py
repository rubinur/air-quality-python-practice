"""NetCDF Lesson 1: create, open, explore, subset and plot a NetCDF file with xarray.

Setup (once):  conda install -c conda-forge xarray netcdf4 matplotlib
Run:           python netcdf_lesson1.py
"""
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt

# --- Create a practice NetCDF file (pretend this came from a model) ---
time = pd.date_range("2026-01-01", periods=24, freq="h")
lat = np.linspace(59.8, 60.0, 5)
lon = np.linspace(10.6, 10.9, 6)
rng = np.random.default_rng(0)
hours = time.hour.values[:, None, None]
no2 = (20 + 15 * np.exp(-((hours - 8) ** 2) / 8) + 15 * np.exp(-((hours - 17) ** 2) / 8)
       + rng.normal(0, 2, (24, 5, 6)))

ds = xr.Dataset(
    {"no2": (("time", "lat", "lon"), no2.astype("float32"),
             {"long_name": "Nitrogen dioxide concentration",
              "units": "ug m-3",
              "standard_name": "mass_concentration_of_nitrogen_dioxide_in_air"})},
    coords={"time": time,
            "lat": ("lat", lat, {"units": "degrees_north"}),
            "lon": ("lon", lon, {"units": "degrees_east"})},
    attrs={"title": "Practice NO2 field for Oslo", "Conventions": "CF-1.8"},
)
ds.to_netcdf("oslo_no2_practice.nc")

# --- 1. Open and look at the structure ---
ds = xr.open_dataset("oslo_no2_practice.nc")
print(ds)
print("Units:", ds["no2"].attrs["units"])

# --- 2. Select data ---
point = ds["no2"].sel(lat=59.9, lon=10.75, method="nearest")  # one location, all hours
morning = ds["no2"].sel(time="2026-01-01T08:00")               # one hour, whole map

# --- 3. Calculate ---
print("Daily mean NO2:", float(ds["no2"].mean()))
hourly_avg = ds["no2"].mean(dim=["lat", "lon"])
print("Peak hour:", hourly_avg.idxmax().values)

# --- 4. Plot ---
point.plot(marker="o"); plt.title("NO2 at one point in Oslo"); plt.show()
morning.plot(); plt.title("NO2 map at 08:00"); plt.show()

# --- Exercises ---
# 1. Print NO2 at the north-east corner (highest lat, highest lon) at 12:00.
# 2. Find the maximum NO2 anywhere, and when and where it happens.
# 3. Make a daily-mean map: .mean(dim="time") then .plot().
# 4. Add no2_ppb (1 ppb NO2 ~ 1.88 ug/m3) with a units attribute and save to a new file.
# Tip: in the terminal, `ncdump -h oslo_no2_practice.nc` shows the file header.
