
import math
from pathlib import Path

import pandas as pd
import geopandas as gpd

from pyrosm import OSM
from shapely.geometry import Point, box


# =====================================================
# 1. CONFIGURATION
# =====================================================

INPUT_FILE = Path("ground_stations_2018_2019.csv")

ROAD_DIR = Path("../data/raw/roads")
OUTPUT_DIR = Path("../data/processed/no2_ground_station")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PBF_FILES = {
    2018: ROAD_DIR / "india-180101.osm.pbf",
    2019: ROAD_DIR / "india-190101.osm.pbf"
}

BUFFERS = {
    1: 1000,
    3: 3000,
    5: 5000
}

MAJOR_HIGHWAYS = {
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
    "tertiary",
    "tertiary_link"
}

TILE_SIZE = 5

# Margin around each tile, in degrees
TILE_MARGIN = 0.15

# Keep one worker initially for Mac stability
WORKERS = 1


# =====================================================
# 2. LOAD STATIONS
# =====================================================

stations = pd.read_csv(INPUT_FILE)

stations["lat"] = pd.to_numeric(
    stations["lat"], errors="coerce"
)

stations["lon"] = pd.to_numeric(
    stations["lon"], errors="coerce"
)

stations = stations.dropna(
    subset=["station", "lat", "lon"]
)

stations = stations[
    stations["lat"].between(-90, 90)
    & stations["lon"].between(-180, 180)
].copy()

stations = stations.drop_duplicates(
    subset=["station", "lat", "lon"]
).reset_index(drop=True)

if stations.empty:
    raise ValueError("No valid station coordinates found.")

stations["tile_lat"] = (
    stations["lat"] // TILE_SIZE
).astype(int)

stations["tile_lon"] = (
    stations["lon"] // TILE_SIZE
).astype(int)

print("Number of stations:", len(stations))


# =====================================================
# 3. HELPER: ZERO-ROAD RESULT
# =====================================================

def empty_station_result(station):

    result = {
        "station": station["station"],
        "lat": float(station["lat"]),
        "lon": float(station["lon"])
    }

    for buffer_km in BUFFERS:

        result[f"road_length_km_{buffer_km}km"] = 0.0

        result[f"road_density_{buffer_km}km"] = 0.0

        result[
            f"major_road_length_km_{buffer_km}km"
        ] = 0.0

        result[
            f"major_road_density_{buffer_km}km"
        ] = 0.0

    return result


# =====================================================
# 4. CALCULATE FEATURES FOR ONE STATION
# =====================================================

def calculate_station_features(station, roads):

    lat = float(station["lat"])
    lon = float(station["lon"])

    if roads.empty:
        return empty_station_result(station)

    # ---------------------------------------------
    # Search area in geographic coordinates
    # ---------------------------------------------

    delta_lat = 5.1 / 111.32

    delta_lon = (
        5.1 / (111.32 * math.cos(math.radians(lat)))
    )

    search_area = box(
        lon - delta_lon,
        lat - delta_lat,
        lon + delta_lon,
        lat + delta_lat
    )

    # ---------------------------------------------
    # Find candidate roads using spatial index
    # ---------------------------------------------

    positions = roads.sindex.query(search_area)

    candidate_roads = roads.iloc[positions].copy()

    # Exact spatial filter
    candidate_roads = candidate_roads[
        candidate_roads.geometry.intersects(search_area)
    ].copy()

    if candidate_roads.empty:
        return empty_station_result(station)

    # ---------------------------------------------
    # Project to local metric coordinate system
    # ---------------------------------------------

    local_crs = (
        f"+proj=aeqd +lat_0={lat} +lon_0={lon} "
        "+datum=WGS84 +units=m +no_defs"
    )

    roads_metric = candidate_roads.to_crs(local_crs)

    station_point = Point(0, 0)

    # ---------------------------------------------
    # Identify major roads
    # ---------------------------------------------

    major_mask = (
        roads_metric["highway"]
        .astype("string")
        .isin(MAJOR_HIGHWAYS)
    )

    major_roads = roads_metric.loc[major_mask]

    result = {
        "station": station["station"],
        "lat": lat,
        "lon": lon
    }

    # ---------------------------------------------
    # Calculate all buffer features
    # ---------------------------------------------

    for buffer_km, radius_m in BUFFERS.items():

        buffer = station_point.buffer(radius_m)

        area_km2 = math.pi * buffer_km ** 2

        # Clip total road network
        clipped_roads = (
            roads_metric.geometry.intersection(buffer)
        )

        total_length_km = (
            clipped_roads.length.sum() / 1000
        )

        # Clip major roads
        clipped_major = (
            major_roads.geometry.intersection(buffer)
        )

        major_length_km = (
            clipped_major.length.sum() / 1000
        )

        result[
            f"road_length_km_{buffer_km}km"
        ] = total_length_km

        result[
            f"road_density_{buffer_km}km"
        ] = total_length_km / area_km2

        result[
            f"major_road_length_km_{buffer_km}km"
        ] = major_length_km

        result[
            f"major_road_density_{buffer_km}km"
        ] = major_length_km / area_km2

    return result


# =====================================================
# 5. PROCESS ONE HISTORICAL SNAPSHOT
# =====================================================

def process_year(year, pbf_file):

    print(f"\n{'=' * 55}")
    print(f"Processing OSM snapshot: {year}")
    print(f"{'=' * 55}")

    if not pbf_file.exists():
        raise FileNotFoundError(
            f"OSM file not found: {pbf_file.resolve()}"
        )

    year_stations = stations.copy()

    results = []

    grouped = year_stations.groupby(
        ["tile_lat", "tile_lon"],
        sort=True
    )

    total_tiles = len(grouped)

    print("Geographical tiles:", total_tiles)

    # ---------------------------------------------
    # Process each geographical tile
    # ---------------------------------------------

    for tile_number, (
        (tile_lat, tile_lon), group
    ) in enumerate(grouped, start=1):

        print(
            f"\nTile {tile_number}/{total_tiles}: "
            f"lat={tile_lat}, lon={tile_lon}"
        )

        min_lon = tile_lon * TILE_SIZE - TILE_MARGIN
        max_lon = (tile_lon + 1) * TILE_SIZE + TILE_MARGIN

        min_lat = tile_lat * TILE_SIZE - TILE_MARGIN
        max_lat = (tile_lat + 1) * TILE_SIZE + TILE_MARGIN

        bbox = [
            min_lon,
            min_lat,
            max_lon,
            max_lat
        ]

        # -----------------------------------------
        # Read OSM roads
        # -----------------------------------------

        osm = OSM(
            str(pbf_file),
            bounding_box=bbox,
            engine="out_of_core",
            workers=WORKERS
        )

        roads = osm.get_network(
            network_type="driving+service"
        )

        if roads is None or roads.empty:

            print("No roads found in this tile.")

            for _, station in group.iterrows():
                results.append(
                    empty_station_result(station)
                )

            continue

        # -----------------------------------------
        # Ensure geographic CRS
        # -----------------------------------------

        if roads.crs is None:
            raise ValueError(
                "Pyrosm returned roads without a CRS."
            )

        roads = roads.to_crs("EPSG:4326")

        # -----------------------------------------
        # Keep valid linear geometries
        # -----------------------------------------

        roads = roads[
            roads.geometry.notna()
            & ~roads.geometry.is_empty
            & roads.geom_type.isin([
                "LineString",
                "MultiLineString"
            ])
        ].copy()

        print("Road features extracted:", len(roads))

        if roads.empty:

            for _, station in group.iterrows():
                results.append(
                    empty_station_result(station)
                )

            continue

        # -----------------------------------------
        # Process stations in this tile
        # -----------------------------------------

        for station_number, (_, station) in enumerate(
            group.iterrows(), start=1
        ):

            features = calculate_station_features(
                station,
                roads
            )

            results.append(features)

            if station_number % 10 == 0:
                print(
                    f"Processed {station_number}/"
                    f"{len(group)} stations"
                )

        del osm, roads

    # =================================================
    # 6. SAVE RESULTS
    # =================================================

    output = pd.DataFrame(results)

    output["year"] = year

    # Ensure one output row per station
    if output.duplicated(
        subset=["station", "lat", "lon"]
    ).any():

        raise ValueError(
            "Duplicate station results detected."
        )

    output_file = (
        OUTPUT_DIR / f"road_features_{year}.csv"
    )

    output.to_csv(
        output_file,
        index=False
    )

    print("\nSaved:", output_file.resolve())
    print("Output shape:", output.shape)

    return output


# =====================================================
# 7. MAIN
# =====================================================

def main():

    for year, pbf_file in PBF_FILES.items():

        process_year(year, pbf_file)

    print("\nAll OSM extraction tasks completed!")


if __name__ == "__main__":
    main()
