
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
import numpy as np

from datetime import datetime, timezone
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib import dates as mdates

# ---------------------------- Configuration ----------------------------

START_DATE = "2013-01-01"
CURRENT_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")

OUTPUT_FILE = "BTC_Risk_Index.png"

# ---------------------------- Download data ----------------------------

print("Downloading BTC data from Yahoo Finance...")


def get_crypto_data(start_date, end_date):

    try:

        btc = yf.download(
            "BTC-USD",
            start=start_date,
            end=end_date,
            interval="1d",
            auto_adjust=False,
            progress=False,
            threads=False
        )

        if btc.empty:
            raise RuntimeError(
                "Yahoo Finance returned no BTC data."
            )

        # Handle MultiIndex columns

        if isinstance(btc.columns, pd.MultiIndex):
            btc.columns = btc.columns.get_level_values(0)

        df = btc[["Close"]].copy()

        # Normalize dates

        df.index = pd.to_datetime(df.index)

        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)

        df = df.dropna()

        df = df[df["Close"] > 0]

        df = df.sort_index()

        print("BTC data downloaded successfully!")

        return df

    except Exception as error:

        raise RuntimeError(
            f"Yahoo Finance download failed: {error}"
        ) from error


# ---------------------------- Load BTC data ----------------------------

btc = get_crypto_data(START_DATE, CURRENT_DATE)

if btc.empty:
    raise RuntimeError("BTC dataset is empty.")

print(
    f"Data available from {btc.index[0].date()} "
    f"to {btc.index[-1].date()}"
)

print(f"Total days: {len(btc)}")


# ---------------------------- Calculate Risk Index ----------------------------

print("\nCalculating Risk Index...")

window_days = 730

btc["Min_Rolling"] = btc["Close"].rolling(
    window=window_days,
    min_periods=180
).min()

btc["Max_Rolling"] = btc["Close"].rolling(
    window=window_days,
    min_periods=180
).max()

# Calculate normalized Risk Index

price_range = btc["Max_Rolling"] - btc["Min_Rolling"]

btc["Risk_Index"] = (
    btc["Close"] - btc["Min_Rolling"]
) / price_range.replace(0, np.nan)

btc["Risk_Index"] = (
    btc["Risk_Index"]
    .bfill()
    .fillna(0.5)
    .clip(0, 1)
)

# Smooth Risk Index

btc["Risk_Index_Smooth"] = btc["Risk_Index"].rolling(
    window=7,
    center=True,
    min_periods=1
).mean()

print(
    f"Risk Index range: "
    f"{btc['Risk_Index_Smooth'].min():.3f} - "
    f"{btc['Risk_Index_Smooth'].max():.3f}"
)


# ---------------------------- Create colored line plot ----------------------------

plt.style.use("dark_background")

fig, ax = plt.subplots(figsize=(16, 7))

fig.patch.set_facecolor("#0a0a0a")
ax.set_facecolor("#0a0a0a")

# Convert dates to numerical values

dates_numeric = mdates.date2num(btc.index)

risk_values = btc["Risk_Index_Smooth"].values

# Create line segments

points = np.array(
    [dates_numeric, risk_values]
).T.reshape(-1, 1, 2)

segments = np.concatenate(
    [points[:-1], points[1:]],
    axis=1
)

# Define risk color gradient

colors_list = [
    "#3b82f6",  # Very Low
    "#22c55e",  # Low
    "#eae308",  # Medium
    "#f97316",  # High
    "#ef4444"   # Very High
]

n_bins = 100

cmap = LinearSegmentedColormap.from_list(
    "risk",
    colors_list,
    N=n_bins
)

# Create colored line

lc = LineCollection(
    segments,
    cmap=cmap,
    linewidth=2.5,
    alpha=0.9
)

lc.set_array(risk_values[:-1])

lc.set_clim(0, 1)

ax.add_collection(lc)


# ---------------------------- Styling ----------------------------

time_range = (
    btc.index[-1] - btc.index[0]
).days

margin_days = pd.Timedelta(
    days=int(time_range * 0.02)
)

ax.set_xlim(
    btc.index[0],
    btc.index[-1] + margin_days
)

ax.set_ylim(-0.05, 1.05)

# Y-axis percentages

ax.set_yticks([
    0, 0.1, 0.2, 0.3, 0.4,
    0.5, 0.6, 0.7, 0.8, 0.9, 1.0
])

ax.set_yticklabels([
    "0%", "10%", "20%", "30%", "40%",
    "50%", "60%", "70%", "80%", "90%", "100%"
])

# Risk reference levels

risk_levels = [0.2, 0.4, 0.6, 0.8]

for level in risk_levels:

    ax.axhline(
        level,
        color="gray",
        linewidth=0.5,
        linestyle=":",
        alpha=0.3
    )

# Titles and labels

ax.set_title(
    "BTC Risk Index",
    fontsize=20,
    fontweight="bold",
    color="white",
    pad=20
)

ax.set_xlabel(
    "Date",
    fontsize=13,
    color="white"
)

ax.set_ylabel(
    "Risk",
    fontsize=13,
    color="white"
)

ax.grid(
    alpha=0.1,
    color="gray",
    linestyle="-",
    linewidth=0.5
)

# Date formatting

fig.autofmt_xdate()

ax.xaxis.set_major_locator(
    mdates.YearLocator()
)

ax.xaxis.set_major_formatter(
    mdates.DateFormatter("%b '%y")
)


# ---------------------------- Legend ----------------------------

legend_elements = [

    Rectangle(
        (0, 0), 1, 1,
        fc="#3b82f6",
        label="0.0 - 0.2"
    ),

    Rectangle(
        (0, 0), 1, 1,
        fc="#22c55e",
        label="0.2 - 0.4"
    ),

    Rectangle(
        (0, 0), 1, 1,
        fc="#eae308",
        label="0.4 - 0.6"
    ),

    Rectangle(
        (0, 0), 1, 1,
        fc="#f97316",
        label="0.6 - 0.8"
    ),

    Rectangle(
        (0, 0), 1, 1,
        fc="#ef4444",
        label="0.8 - 1.0"
    )

]

ax.legend(
    handles=legend_elements,
    loc="upper left",
    fontsize=10,
    framealpha=0.9,
    ncol=5,
    bbox_to_anchor=(0, -0.08)
)


# ---------------------------- Current Risk Index ----------------------------

current_price = float(btc["Close"].iloc[-1])

current_risk = float(
    btc["Risk_Index_Smooth"].iloc[-1]
)

current_date_str = btc.index[-1].strftime(
    "%d %b %Y"
)

print("\n" + "=" * 60)

print(f"CURRENT DATA ({current_date_str}):")

print(f"   BTC Price: ${current_price:,.0f}")

print(
    f"   Risk Index: {current_risk:.3f} "
    f"({current_risk * 100:.1f}%)"
)

if current_risk < 0.2:

    risk_label = "Very Low"

elif current_risk < 0.4:

    risk_label = "Low"

elif current_risk < 0.6:

    risk_label = "Medium"

elif current_risk < 0.8:

    risk_label = "High"

else:

    risk_label = "Very High"

print(f"   Level: {risk_label}")

print("=" * 60)


# ---------------------------- Save chart ----------------------------

plt.tight_layout()

plt.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight",
    facecolor=fig.get_facecolor()
)

print("\nCHART GENERATED SUCCESSFULLY!")

print(f"Chart saved as: {OUTPUT_FILE}")

plt.show()
