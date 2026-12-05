
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
import numpy as np
from datetime import datetime, timezone
from matplotlib.ticker import FuncFormatter

# ---------------------------- Configuration ----------------------------

START_DATE = "2013-01-01"
CURRENT_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")

OUTPUT_FILE = "BTC_ROI_from_Bottom.png"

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


# ---------------------------- Cycles ----------------------------

cycles = {
    "Cycle 1 (2015)": ("2015-01-14", "2017-12-17"),
    "Cycle 2 (2018)": ("2018-12-16", "2021-11-08"),
    "Cycle 3 (2022)": ("2022-11-09", "2025-10-06"),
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

    bottom_date_str, peak_date_str = dates

    bottom_date = pd.Timestamp(bottom_date_str)

    # Find nearest available bottom date

    if bottom_date not in btc.index:

        nearest_idx = btc.index.get_indexer(
            [bottom_date],
            method="nearest"
        )[0]

        bottom_date = btc.index[nearest_idx]

    bottom_price = float(btc.loc[bottom_date, "Close"])

    print(f"\n{cycle_name}")

    print(
        f"  Bottom: ${bottom_price:,.2f} "
        f"at {bottom_date.date()}"
    )

    # Determine cycle end date

    if peak_date_str is None:

        end_date = btc.index[-1]

    else:

        end_date = pd.Timestamp(peak_date_str)

        if end_date not in btc.index:

            nearest_idx = btc.index.get_indexer(
                [end_date],
                method="nearest"
            )[0]

            end_date = btc.index[nearest_idx]

    # Extract data from bottom to peak

    after_bottom = btc.loc[bottom_date:end_date].copy()

    if after_bottom.empty:
        continue

    after_bottom = after_bottom.reset_index(drop=True)

    # Calculate ROI

    after_bottom["ROI"] = (
        after_bottom["Close"] / bottom_price
    )

    after_bottom["Days"] = range(len(after_bottom))

    # ---------------- Outlier removal ----------------

    roi_values = after_bottom["ROI"].copy()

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

    after_bottom["ROI"] = roi_values.interpolate(
        method="linear"
    ).ffill().bfill()

    # ---------------- Peak calculation ----------------

    max_day = len(after_bottom) - 1

    max_price = float(
        after_bottom.loc[max_day, "Close"]
    )

    max_roi = (
        max_price / bottom_price - 1
    ) * 100

    print(
        f"  Peak: +{max_roi:.1f}% "
        f"(${max_price:,.2f}) "
        f"after {max_day} days"
    )

    # Store final ROI for Y-axis ticks

    final_roi = after_bottom["ROI"].iloc[-1]

    peak_rois.append(final_roi)

    # Plot cycle

    ax.plot(
        after_bottom["Days"],
        after_bottom["ROI"],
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
    "Bitcoin: ROI Bottom -> ATH",
    fontsize=18,
    fontweight="bold",
    color="white",
    pad=20
)

ax.set_xlabel(
    "Days from Bottom",
    fontsize=13,
    color="white"
)

ax.set_ylabel(
    "ROI % from Bottom",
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
        "No valid ROI cycles were calculated."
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
