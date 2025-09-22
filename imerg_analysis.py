"""
Script to analyze and plot IMERG daily precipitation data over a specified region and time period.

data can be downloaded from https://disc.gsfc.nasa.gov/datasets/GPM_3IMERGDF_07/summary?keywords=imerg

"""

import os
import glob
import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import re
from joblib import Parallel, delayed


# === USER INPUTS ===
data_dir             = "/Users/ewellmeyer/Documents/research/IMERG/day"
lat_bounds           = (25.5, 26) # lat bounds 
lon_bounds           = (-80.5, -80.1) # lon bounds
months_of_year       = [8]
output_unit          = "mm/day"      # "mm/hr", "mm/day" or "mm/month"
outlier_pctile_upper = 0.9         # upper bound percentile to include (e.g., 0.99 keeps values <= 99th percentile)
outlier_pctile_lower = 0           # lower bound percentile to include (e.g., 0.05 keeps values >= 5th percentile)
n_jobs               = -1            # Number of CPU cores to use for parallel processing. -1 means use all available cores.


def process_file(fn, lat_bounds, lon_bounds, months_of_year, output_unit):
    """
    Processes a single IMERG NetCDF file.
    Reads, subsets, converts units, and calculates the daily mean precipitation.
    Returns a tuple of (date, mean_precipitation).
    """
    try:
        with xr.open_dataset(fn, decode_times=True) as ds:
            
            # grab the timestamp
            tm = pd.to_datetime(ds['time'].values[0])
            
            # This check is redundant if filenames are pre-filtered, but is good for safety
            if tm.month not in months_of_year:
                return None
            
            # spatial subset + unit conversion
            sub    = ds.sel(lat=slice(*lat_bounds), lon=slice(*lon_bounds))
            precip = sub["precipitation"]
            
            # collapse to one number per day
            daily_mean = precip.mean(dim=("time","lat","lon")).item()
            return (tm, daily_mean)
            
    except Exception as e:
        print(f"Error processing file {fn}: {e}")
        return None

# === Main Script Logic ===

# --- OPTIMIZATION 1: Filter files by filename before opening ---
print("Finding and filtering files by month...")
all_files = sorted(glob.glob(os.path.join(data_dir, "IMERG.*.nc4")))
files_to_process = []
# IMERG filenames are like '3B-DAY.MS.MRG.3IMERG.20230901-S000000-E235959.V07B.nc4'
# We extract the date part '20230901'
date_pattern = re.compile(r'\.(\d{8})-S')

for fn in all_files:
    match = date_pattern.search(os.path.basename(fn))
    if match:
        date_str = match.group(1)
        month = int(date_str[4:6])
        if month in months_of_year:
            files_to_process.append(fn)

print(f"Found {len(all_files)} total files.")
print(f"Will process {len(files_to_process)} files for months: {months_of_year}")


# --- OPTIMIZATION 2: Process files in parallel ---
print(f"Processing files in parallel on {os.cpu_count()} cores...")
results = Parallel(n_jobs=n_jobs)(
    delayed(process_file)(fn, lat_bounds, lon_bounds, months_of_year, output_unit) 
    for fn in files_to_process
)

# Filter out None results from any failed files
results = [r for r in results if r is not None]

# Unpack results
dates, means = zip(*results)

# build DataFrame
print("Building DataFrame and calculating statistics...")
df = pd.DataFrame({
    'date': dates,
    'daily_mean': means
}).sort_values('date')

# compute outlier thresholds and filter
threshold_upper = df['daily_mean'].quantile(outlier_pctile_upper)
threshold_lower = df['daily_mean'].quantile(outlier_pctile_lower)
df_filtered = df[
    (df['daily_mean'] >= threshold_lower) &
    (df['daily_mean'] <= threshold_upper)
]

# --- compute annual (yearly) mean of filtered daily values ---
df_filtered['year'] = df_filtered['date'].dt.year
df_yearly = (
    df_filtered
    .groupby('year', as_index=False)['daily_mean']
    .mean()
)
df_yearly['year_dt'] = pd.to_datetime(df_yearly['year'], format='%Y')

# --- compute annual (yearly) mean of raw daily values ---
df['year'] = df['date'].dt.year
df_yearly_raw = (df.groupby('year', as_index=False)['daily_mean'].mean())
df_yearly_raw['year_dt'] = pd.to_datetime(df_yearly_raw['year'], format='%Y')


# === PLOT with INSET MAP ===
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.patches as mpatches
import seaborn as sns

print("Generating plot...")
# Create the main figure and axes
fig = plt.figure(figsize=(15, 7))
ax = fig.add_subplot(1, 1, 1)

# --- Plot raw daily mean as stems ---
# (Your existing stem plot code for raw data goes here...)
markerline, stemlines, baseline = ax.stem(
    df['date'],
    df['daily_mean'],
    linefmt='-',         
    markerfmt='o',      
    basefmt=' ',       
)
stemlines.set_color('k')
stemlines.set_linewidth(1)
stemlines.set_alpha(0.5)
markerline.set_color('k')
markerline.set_markerfacecolor('gray')
markerline.set_alpha(0.5)
markerline.set_markersize(4)
markerline.set_label('Raw daily mean')


markerline, stemlines, baseline = ax.stem(
    df_filtered['date'],
    df_filtered['daily_mean'],
    linefmt='b-',  # color/style of the stems
    markerfmt='bo',  # color/style of the markers
    basefmt=' ',     # no baseline
    label=f'Filtered {int(100*outlier_pctile_lower)}-{int(100*outlier_pctile_upper)}th pct.'
)
markerline.set_markersize(1)

# --- Plot annual means ---
ax.plot(df_yearly_raw['year_dt'], df_yearly_raw['daily_mean'],
         '-o', markersize=3, label='Time selection mean (raw)', color='gray')
ax.plot(df_yearly['year_dt'], df_yearly['daily_mean'],
         '-s', markersize=6, label='Time selection mean (filtered)', color='red')


# --- Plot trend on annual means ---
x_year = mdates.date2num(df_yearly['year_dt'])
y_year = df_yearly['daily_mean'].values
slope_year, intercept_year = np.polyfit(x_year, y_year, 1)
trend_year = slope_year * x_year + intercept_year
ax.plot(df_yearly['year_dt'], trend_year, '--', linewidth=2,
         label=f'Annual trend ({slope_year*365:.3f} {output_unit}/yr)', color='green')


# --- Format main plot ---
ax.xaxis.set_major_locator(mdates.AutoDateLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.set_ylim(0, 150) 
ax.set_title(
    f"IMERG daily regional mean ({output_unit})\n"
    f"lat {lat_bounds}, lon {lon_bounds}, months {months_of_year}"
)
ax.set_xlabel("Date")
ax.set_ylabel(output_unit)
ax.legend()
ax.grid(True)


# --- Create and add the inset map ---
left, bottom, width, height = [0.80, 0.75, 0.2, 0.2]
ax_map = fig.add_axes(
    [left, bottom, width, height],
    projection=ccrs.PlateCarree()
)
ax_map.set_extent([lon_bounds[0]-1, lon_bounds[1]+1, lat_bounds[0]-1, lat_bounds[1]+1], crs=ccrs.PlateCarree())

# Add map features
ax_map.add_feature(cfeature.LAND)
ax_map.add_feature(cfeature.OCEAN)
ax_map.add_feature(cfeature.COASTLINE)
ax_map.add_feature(cfeature.BORDERS, linestyle=':')
ax_map.add_feature(cfeature.STATES.with_scale('10m'), linestyle=':')


# Add the bounding box rectangle
lon0, lon1 = lon_bounds
lat0, lat1 = lat_bounds
box = mpatches.Rectangle((lon0, lat0), lon1 - lon0, lat1 - lat0,
                         fill=False, edgecolor='red', linewidth=2, transform=ccrs.PlateCarree())
ax_map.add_patch(box)

plt.show()