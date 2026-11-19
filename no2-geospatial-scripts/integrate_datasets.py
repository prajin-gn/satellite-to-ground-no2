
from pathlib import Path

import pandas as pd
import numpy as np


# --------------------------------------------------
# PATHS
# --------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

RAW_DIR = PROJECT_DIR / "data" / "raw"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed" / "no2_ground_station"

GROUND_DIR = RAW_DIR / "ground_NO2"
TROPOMI_DIR = RAW_DIR / "NO2_TROPOMI"
AUX_DIR = RAW_DIR / "NO2_Auxiliary_Features"
WORLDPOP_DIR = RAW_DIR / "NO2_WorldPop"
ROAD_DIR = RAW_DIR / "roads"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

YEARS = [2018, 2019]
BUFFERS = [1, 3, 5]

# Maximum permitted difference between satellite and
# ground observation timestamps.
MATCH_TOLERANCE = pd.Timedelta("1h")


# --------------------------------------------------
# HELPER: READ CSV
# --------------------------------------------------

def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    return pd.read_csv(path)


# --------------------------------------------------
# 1. AUXILIARY FEATURES
# --------------------------------------------------

def load_auxiliary_features():

    frames = []

    for year in YEARS:
        for buffer_km in BUFFERS:

            path = (
                AUX_DIR /
                f"aux_features_{year}_{buffer_km}km.csv"
            )

            df = read_csv(path)

            df["year"] = pd.to_numeric(
                df["year"], errors="raise"
            ).astype(int)

            df["buffer_km"] = pd.to_numeric(
                df["buffer_km"], errors="raise"
            ).astype(int)

            frames.append(df)

    data = pd.concat(frames, ignore_index=True)

    # Remove metadata and coordinate columns.
    excluded = {
        "system:index",
        ".geo",
        "station",
        "lat",
        "lon",
        "year",
        "buffer_km"
    }

    feature_cols = [
        col for col in data.columns
        if col not in excluded
    ]

    # One row per station/year, with separate
    # columns for each buffer size.
    wide = data.pivot(
        index=["station", "year"],
        columns="buffer_km",
        values=feature_cols
    )

    wide.columns = [
        f"{feature}_{int(buffer)}km"
        for feature, buffer in wide.columns
    ]

    wide = wide.reset_index()

    print("Auxiliary features:", wide.shape)

    return wide


# --------------------------------------------------
# 2. WORLDPOP FEATURES
# --------------------------------------------------

def load_worldpop_features():

    frames = []

    for year in YEARS:
        for buffer_km in BUFFERS:

            path = (
                WORLDPOP_DIR /
                f"worldpop_{year}_{buffer_km}km.csv"
            )

            df = read_csv(path)

            df["year"] = pd.to_numeric(
                df["year"], errors="raise"
            ).astype(int)

            df["buffer_km"] = pd.to_numeric(
                df["buffer_km"], errors="raise"
            ).astype(int)

            frames.append(df)

    data = pd.concat(frames, ignore_index=True)

    feature_cols = [
        "population_count",
        "population_density"
    ]

    wide = data.pivot(
        index=["station", "year"],
        columns="buffer_km",
        values=feature_cols
    )

    wide.columns = [
        f"{feature}_{int(buffer)}km"
        for feature, buffer in wide.columns
    ]

    wide = wide.reset_index()

    print("WorldPop features:", wide.shape)

    return wide


# --------------------------------------------------
# 3. ROAD FEATURES
# --------------------------------------------------

def load_road_features():

    frames = []

    for year in YEARS:

        path = ROAD_DIR / f"road_features_{year}.csv"

        df = read_csv(path)

        df["year"] = pd.to_numeric(
            df["year"], errors="raise"
        ).astype(int)

        # Ground coordinates will be retained from
        # the master ground dataset.
        df = df.drop(
            columns=["lat", "lon"],
            errors="ignore"
        )

        frames.append(df)

    roads = pd.concat(frames, ignore_index=True)

    if roads.duplicated(["station", "year"]).any():
        raise ValueError(
            "Duplicate station/year records in road features."
        )

    print("Road features:", roads.shape)

    return roads


# --------------------------------------------------
# 4. COMBINE ALL STATIC FEATURES
# --------------------------------------------------

def build_static_features():

    auxiliary = load_auxiliary_features()
    worldpop = load_worldpop_features()
    roads = load_road_features()

    static = auxiliary.merge(
        worldpop,
        on=["station", "year"],
        how="outer",
        validate="one_to_one"
    )

    static = static.merge(
        roads,
        on=["station", "year"],
        how="outer",
        validate="one_to_one"
    )

    if static.duplicated(["station", "year"]).any():
        raise ValueError(
            "Duplicate station/year records in static features."
        )

    print("Combined static features:", static.shape)

    return static


# --------------------------------------------------
# 5. LOAD GROUND DATA
# --------------------------------------------------

def load_ground_data():

    path = GROUND_DIR / "ground_no2_2018_2019.csv"

    ground = read_csv(path)

    ground["From Date"] = pd.to_datetime(
        ground["From Date"]
    )

    ground["To Date"] = pd.to_datetime(
        ground["To Date"]
    )

    ground["year"] = ground["From Date"].dt.year

    ground = ground.rename(
        columns={"NO2": "ground_no2"}
    )

    # Use the midpoint of the measurement interval.
    ground["ground_time"] = (
        ground["From Date"] +
        (ground["To Date"] - ground["From Date"]) / 2
    )

    if ground.duplicated(["station", "From Date"]).any():
        raise ValueError(
            "Duplicate ground observations found."
        )

    print("Ground observations:", ground.shape)

    return ground


# --------------------------------------------------
# 6. LOAD TROPOMI DATA
# --------------------------------------------------

def load_tropomi_data():

    frames = []

    for year in YEARS:

        path = TROPOMI_DIR / f"tropomi_no2_{year}.csv"

        df = read_csv(path)

        df["satellite_time_ist"] = pd.to_datetime(
            df["satellite_time_ist"]
        )

        df["satellite_time_utc"] = pd.to_datetime(
            df["satellite_time_utc"]
        )

        df["year"] = df["satellite_time_ist"].dt.year

        frames.append(df)

    tropomi = pd.concat(frames, ignore_index=True)

    if tropomi.duplicated(
        ["station", "satellite_time_ist"]
    ).any():
        raise ValueError(
            "Duplicate station/satellite timestamp records found."
        )

    print("TROPOMI observations:", tropomi.shape)

    return tropomi


# --------------------------------------------------
# 7. MATCH TROPOMI WITH GROUND OBSERVATIONS
# --------------------------------------------------

def match_tropomi_ground(tropomi, ground):

    matched_frames = []

    for year in YEARS:

        sat = tropomi[
            tropomi["year"] == year
        ].copy()

        grd = ground[
            ground["year"] == year
        ].copy()

        # Retain only relevant satellite columns.
        sat = sat[
            [
                "station",
                "lat",
                "lon",
                "year",
                "image_id",
                "satellite_time_ist",
                "satellite_time_utc",
                "cloud_fraction",
                "tropospheric_NO2_column_number_density"
            ]
        ].rename(
            columns={
                "lat": "satellite_lat",
                "lon": "satellite_lon"
            }
        )

        # Retain ground coordinates and target.
        grd = grd[
            [
                "station",
                "lat",
                "lon",
                "From Date",
                "To Date",
                "ground_time",
                "ground_no2"
            ]
        ]

        # merge_asof requires sorting by the time key.
        sat = sat.sort_values("satellite_time_ist")
        grd = grd.sort_values("ground_time")

        result = pd.merge_asof(
            sat,
            grd,
            left_on="satellite_time_ist",
            right_on="ground_time",
            by="station",
            direction="nearest",
            tolerance=MATCH_TOLERANCE
        )

        result["time_difference_minutes"] = (
            result["satellite_time_ist"] -
            result["ground_time"]
        ).dt.total_seconds() / 60

        matched_frames.append(result)

        count = result["ground_no2"].notna().sum()

        print(
            f"{year}: {count:,} / {len(result):,} "
            "TROPOMI observations matched"
        )

    return pd.concat(matched_frames, ignore_index=True)


# --------------------------------------------------
# 8. MAIN
# --------------------------------------------------

def main():

    print("\nBuilding static features...")

    static = build_static_features()

    print("\nLoading ground observations...")

    ground = load_ground_data()

    # Attach static features to every ground observation.
    ground_static = ground.merge(
        static,
        on=["station", "year"],
        how="left",
        validate="many_to_one",
        indicator=True
    )

    print(
        "\nGround observations with static features:",
        ground_static.shape
    )

    print(
        "Ground rows without static feature match:",
        (ground_static["_merge"] == "left_only").sum()
    )

    ground_static = ground_static.drop(columns="_merge")

    ground_static.to_csv(
        OUTPUT_DIR / "ground_static_features_all.csv",
        index=False
    )

    print("\nLoading TROPOMI observations...")

    tropomi = load_tropomi_data()

    print("\nMatching TROPOMI and ground observations...")

    pairs = match_tropomi_ground(tropomi, ground)

    # Preserve all satellite observations for auditing.
    pairs.to_csv(
        OUTPUT_DIR / "tropomi_ground_pairs_all.csv",
        index=False
    )

    # Keep only observations with a valid ground target.
    integrated = pairs.dropna(
        subset=["ground_no2"]
    ).copy()

    # Add station/year static features.
    integrated = integrated.merge(
        static,
        on=["station", "year"],
        how="left",
        validate="many_to_one",
        indicator=True
    )

    print(
        "\nMatched observations without static features:",
        (integrated["_merge"] == "left_only").sum()
    )

    integrated = integrated.drop(columns="_merge")

    # Save final integrated dataset.
    output_path = OUTPUT_DIR / "integrated_no2_dataset.csv"

    integrated.to_csv(
        output_path,
        index=False
    )

    print("\n----------------------------------")
    print("INTEGRATION COMPLETED")
    print("----------------------------------")

    print("All ground observations:", len(ground_static))
    print("All TROPOMI observations:", len(pairs))
    print("Matched observations:", len(integrated))
    print("Final columns:", len(integrated.columns))

    print("\nSaved files:")
    print(OUTPUT_DIR / "ground_static_features_all.csv")
    print(OUTPUT_DIR / "tropomi_ground_pairs_all.csv")
    print(output_path)


if __name__ == "__main__":
    main()

