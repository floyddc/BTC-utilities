
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
import numpy as np

from datetime import datetime, timezone
from matplotlib.ticker import FuncFormatter

# ---------------------------- Configuration ----------------------------

START_DATE = "2012-01-01"
CURRENT_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")

OUTPUT_FILE = "BTC_ROI_from_Halving.png"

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


# ---------------------------- Cycles (halving to halving) ----------------------------

cycles = {
    "Halving 1-2": ("2012-11-28", "2016-07-09"),
    "Halving 2-3": ("2016-07-09", "2020-05-11"),
    "Halving 3-4": ("2020-05-11", "2024-04-19"),
    "Halving 4-5": ("2024-04-19", None),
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

peak_rois = []


for idx, (cycle_name, dates) in enumerate(cycles.items()):

    halving_start_str, halving_end_str = dates

    requested_start = pd.Timestamp(halving_start_str)

    # Find first available date on or after halving

    start_idx = btc.index.searchsorted(requested_start)

    if start_idx >= len(btc.index):

        print(
            f"\nSkipping {cycle_name}: "
            "No data available after halving date."
        )

        continue

    halving_start = btc.index[start_idx]

    start_price = float(
        btc.loc[halving_start, "Close"]
    )

    print(f"\n{cycle_name}")

    if halving_start != requested_start:

        print(
            f"  Requested halving date: "
            f"{requested_start.date()}"
        )

        print(
            f"  First available date: "
            f"{halving_start.date()}"
        )

    print(
        f"  Halving Start: ${start_price:,.2f} "
        f"at {halving_start.date()}"
    )

    # Determine cycle end date

    if halving_end_str is None:

        end_date = btc.index[-1]

    else:

        requested_end = pd.Timestamp(halving_end_str)

        # Find nearest available date

        if requested_end not in btc.index:

            nearest_idx = btc.index.get_indexer(
                [requested_end],
                method="nearest"
            )[0]

            end_date = btc.index[nearest_idx]

        else:

            end_date = requested_end

    # Extract cycle data

    cycle_data = btc.loc[
        halving_start:end_date
    ].copy()

    if cycle_data.empty:
        continue

    cycle_data = cycle_data.reset_index(drop=True)

    # Calculate ROI

    cycle_data["ROI"] = (
        cycle_data["Close"] / start_price
    )

    cycle_data["Days"] = range(len(cycle_data))

    # ---------------- Outlier removal ----------------

    roi_values = cycle_data["ROI"].copy()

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

    # Identify outliers

    outliers = (
        np.abs(roi_values - rolling_median)
        > (3 * rolling_std)
    )

    # Replace outliers with interpolated values

    roi_values[outliers] = np.nan

    cycle_data["ROI"] = roi_values.interpolate(
        method="linear"
    ).ffill().bfill()

    # ---------------- Cycle end calculation ----------------

    max_day = len(cycle_data) - 1

    end_price = float(
        cycle_data.loc[max_day, "Close"]
    )

    cycle_roi = (
        end_price / start_price - 1
    ) * 100

    print(
        f"  Cycle End: +{cycle_roi:.1f}% "
        f"(${end_price:,.2f}) "
        f"after {max_day} days"
    )

    # Store final ROI for Y-axis

    final_roi = cycle_data["ROI"].iloc[-1]

    peak_rois.append(final_roi)

    # Plot cycle

    ax.plot(
        cycle_data["Days"],
        cycle_data["ROI"],
        label=cycle_name,
        color=colors[idx % len(colors)],
        linewidth=1.5,
        alpha=0.9
    )


# ---------------------------- Styling ----------------------------

def format_roi(value, pos):
    """Convert ROI multiplier into percentage."""

    percentage = (value - 1) * 100

    if value >= 1:
        return f"+{percentage:.0f}%"

    return f"{percentage:.0f}%"


ax.set_yscale("log")

ax.yaxis.set_major_formatter(
    FuncFormatter(format_roi)
)

current_ticks = ax.get_yticks()

custom_ticks = sorted(
    set(list(current_ticks) + peak_rois)
)

ax.set_yticks(custom_ticks)

ax.axhline(
    1.0,
    color="gray",
    linewidth=0.5,
    linestyle=":",
    alpha=0.3
)

ax.set_title(
    "Bitcoin: ROI from Halving to Halving",
    fontsize=18,
    fontweight="bold",
    color="white",
    pad=20
)

ax.set_xlabel(
    "Days from Halving",
    fontsize=13,
    color="white"
)

ax.set_ylabel(
    "ROI % from Halving",
    fontsize=13,
    color="white"
)

ax.legend(
    loc="upper left",
    fontsize=11,
    framealpha=0.9
)

ax.grid(
    alpha=0.15,
    color="gray",
    linestyle="-",
    linewidth=0.5
)

# Set Y-axis limits

if peak_rois:

    max_roi = max(peak_rois)

    ax.set_ylim(
        0.98,
        max_roi * 1.15
    )

else:

    raise RuntimeError(
        "No valid halving cycles were calculated."
    )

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
