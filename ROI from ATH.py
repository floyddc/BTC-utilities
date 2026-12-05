
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
import requests
from datetime import datetime, timezone
import numpy as np
from matplotlib.ticker import FuncFormatter
import time

# ---------------------------- Configuration ----------------------------

START_DATE = "2013-01-01"
CURRENT_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")

API_URL = "https://min-api.cryptocompare.com/data/v2/histoday"

OUTPUT_FILE = "BTC_ROI_from_ATH.png"

# ---------------------------- Download data ----------------------------

print("Downloading BTC data from CryptoCompare...")


def get_crypto_data(start_date, end_date):

    print("Connecting to Yahoo Finance...")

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
            raise RuntimeError("Yahoo Finance returned no data.")

        # Handle both standard and MultiIndex columns
        if isinstance(btc.columns, pd.MultiIndex):
            btc.columns = btc.columns.get_level_values(0)

        df = btc[["Close"]].copy()

        df.index = pd.to_datetime(df.index).tz_localize(None)

        df = df.dropna()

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

print("\nBTC DATA DOWNLOADED SUCCESSFULLY")

print(
    f"Data available from {btc.index[0].date()} "
    f"to {btc.index[-1].date()}"
)

print(f"Total days: {len(btc)}")


# ---------------------------- Cycles ----------------------------

cycles = {
    "Cycle 1 (2013)": ("2013-11-29", "2015-01-14"),
    "Cycle 2 (2017)": ("2017-12-17", "2018-12-16"),
    "Cycle 3 (2021)": ("2021-11-08", "2022-11-09"),
    "Cycle 4 (2025)": ("2025-10-06", None),
}


# ---------------------------- Chart setup ----------------------------

plt.style.use("dark_background")

fig, ax = plt.subplots(figsize=(14, 7))

fig.patch.set_facecolor("#0a0a0a")
ax.set_facecolor("#0a0a0a")


# ---------------------------- ROI calculation ----------------------------

colors = [
    "#ef4444",
    "#eae308",
    "#22c55e",
    "#3b82f6"
]

bottom_rois = []


for idx, (cycle_name, dates) in enumerate(cycles.items()):

    peak_date_str, bottom_date_str = dates

    peak_date = pd.Timestamp(peak_date_str)

    # Find nearest available date

    if peak_date not in btc.index:

        nearest_idx = btc.index.get_indexer(
            [peak_date],
            method="nearest"
        )[0]

        peak_date = btc.index[nearest_idx]

    peak_price = float(btc.loc[peak_date, "Close"])

    print(f"\n{cycle_name}")

    print(
        f"  ATH: ${peak_price:,.2f} "
        f"at {peak_date.date()}"
    )

    # Determine cycle end date

    if bottom_date_str is None:

        end_date = btc.index[-1]

    else:

        end_date = pd.Timestamp(bottom_date_str)

        if end_date not in btc.index:

            nearest_idx = btc.index.get_indexer(
                [end_date],
                method="nearest"
            )[0]

            end_date = btc.index[nearest_idx]

    after_peak = btc.loc[peak_date:end_date].copy()

    if after_peak.empty:
        continue

    after_peak = after_peak.reset_index(drop=True)

    # Calculate ROI

    after_peak["ROI"] = after_peak["Close"] / peak_price

    after_peak["Days"] = range(len(after_peak))

    # ---------------- Outlier removal ----------------

    roi_values = after_peak["ROI"].copy()

    rolling_median = roi_values.rolling(
        window=5,
        center=True,
        min_periods=1
    ).median()

    rolling_std = roi_values.rolling(
        window=5,
        center=True,
        min_periods=2
    ).std().fillna(0)

    outliers = (
        np.abs(roi_values - rolling_median)
        > (3 * rolling_std)
    )

    roi_values[outliers] = np.nan

    after_peak["ROI"] = roi_values.interpolate(
        method="linear"
    ).ffill().bfill()

    # ---------------- Bottom calculation ----------------

    min_day = len(after_peak) - 1

    min_price = float(after_peak.loc[min_day, "Close"])

    min_roi = (min_price / peak_price - 1) * 100

    print(
        f"  Bottom: {min_roi:.1f}% "
        f"(${min_price:,.2f}) "
        f"after {min_day} days"
    )

    # Store final ROI value for Y-axis

    final_roi = after_peak["ROI"].iloc[-1]

    bottom_rois.append(final_roi)

    # Plot cycle

    ax.plot(
        after_peak["Days"],
        after_peak["ROI"],
        label=cycle_name,
        color=colors[idx % len(colors)],
        linewidth=1.5,
        alpha=0.9
    )


# ---------------------------- Styling ----------------------------

def format_roi(value, pos):
    """Convert ROI multiplier into percentage."""

    return f"{(value - 1) * 100:.0f}%"


ax.yaxis.set_major_formatter(
    FuncFormatter(format_roi)
)

current_ticks = ax.get_yticks()

custom_ticks = sorted(
    set(list(current_ticks) + bottom_rois)
)

ax.set_yticks(custom_ticks)

ax.axhline(
    0.2,
    color="gray",
    linewidth=0.5,
    linestyle=":",
    alpha=0.3
)

ax.set_title(
    "Bitcoin: ROI ATH -> Bottom",
    fontsize=18,
    fontweight="bold",
    color="white",
    pad=20
)

ax.set_xlabel(
    "Days from ATH",
    fontsize=13,
    color="white"
)

ax.set_ylabel(
    "ROI % from ATH",
    fontsize=13,
    color="white"
)

ax.legend(
    loc="lower right",
    fontsize=11,
    framealpha=0.9
)

ax.grid(
    alpha=0.15,
    color="gray",
    linestyle="-",
    linewidth=0.5
)

ax.set_ylim(-0.1, 1.1)

plt.tight_layout()


# ---------------------------- Save chart ----------------------------

plt.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight",
    facecolor=fig.get_facecolor()
)

print("\n" + "=" * 60)

print("CHART GENERATED SUCCESSFULLY!")

print(f"Chart saved as: {OUTPUT_FILE}")

print("=" * 60)

plt.show()
