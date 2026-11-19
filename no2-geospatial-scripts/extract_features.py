
import ee
from ee import batch
import pandas as pd

# =====================================================
# 1. CONFIGURATION
# =====================================================

PROJECT_ID = "spatial-encoder-492203-j8"

INPUT_FILE = "ground_stations_2018_2019.csv"

YEARS = [2018, 2019]

BUFFER_SIZES = {
    1: 1000,
    3: 3000,
    5: 5000
}

# Dynamic World class probability bands
DW_BANDS = [
    "water",
    "trees",
    "grass",
    "flooded_vegetation",
    "crops",
    "shrub_and_scrub",
    "built",
    "bare",
    "snow_and_ice"
]

# =====================================================
# 2. INITIALIZE EARTH ENGINE
# =====================================================

ee.Initialize(project=PROJECT_ID)

print("Earth Engine initialized successfully!")

# =====================================================
# 3. LOAD GROUND STATIONS
# =====================================================

stations = pd.read_csv(INPUT_FILE)

stations = stations.drop_duplicates(
    subset=["station", "lat", "lon"]
)

stations = stations.dropna(
    subset=["lat", "lon"]
)

# Create Earth Engine FeatureCollection
features = []

for _, row in stations.iterrows():

    point = ee.Geometry.Point([
        float(row["lon"]),
        float(row["lat"])
    ])

    feature = ee.Feature(
        point,
        {
            "station": str(row["station"]),
            "lat": float(row["lat"]),
            "lon": float(row["lon"])
        }
    )

    features.append(feature)

station_fc = ee.FeatureCollection(features)

print("Number of stations:", len(features))

# =====================================================
# 4. LOAD STATIC TERRAIN DATA
# =====================================================

dem = ee.Image("USGS/SRTMGL1_003")

terrain = ee.Terrain.products(dem).select([
    "elevation",
    "slope"
])

# =====================================================
# 5. FUNCTION TO PREPARE MODIS NDVI/EVI
# =====================================================

def prepare_modis(image):

    qa = image.select("DetailedQA")

    # Keep pixels with good MODLAND VI quality
    good_quality = qa.bitwiseAnd(3).eq(0)

    return (
        image
        .updateMask(good_quality)
        .select(["NDVI", "EVI"])
        .multiply(0.0001)
    )


# =====================================================
# 6. FEATURE EXTRACTION
# =====================================================

def extract_features(year, buffer_km, radius_m):

    print(
        f"Preparing extraction: {year}, "
        f"{buffer_km} km buffer"
    )

    start_date = f"{year}-01-01"
    end_date = f"{year + 1}-01-01"

    # ---------------------------------------------
    # Dynamic World: Annual mean class probabilities
    # ---------------------------------------------

    dw = (
        ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
        .filterDate(start_date, end_date)
        .select(DW_BANDS)
        .mean()
    )

    # ---------------------------------------------
    # MODIS: Annual median NDVI and EVI
    # ---------------------------------------------

    modis = (
        ee.ImageCollection("MODIS/061/MOD13Q1")
        .filterDate(start_date, end_date)
        .map(prepare_modis)
        .median()
    )

    # ---------------------------------------------
    # Combine separate resolutions
    # ---------------------------------------------

    def process_station(feature):

        point = feature.geometry()

        buffer = point.buffer(radius_m)

        # Land cover statistics (10 m)
        dw_stats = dw.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=buffer,
            scale=10,
            maxPixels=1e8,
            tileScale=4
        )

        # Vegetation statistics (250 m)
        modis_stats = modis.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=buffer,
            scale=250,
            maxPixels=1e8,
            tileScale=4
        )

        # Terrain statistics (30 m)
        terrain_stats = terrain.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=buffer,
            scale=30,
            maxPixels=1e8,
            tileScale=4
        )

        # Preserve original station information
        result = ee.Feature(
            point,
            feature.toDictionary()
        )

        result = (
            result
            .set(dw_stats)
            .set(modis_stats)
            .set(terrain_stats)
            .set({
                "year": year,
                "buffer_km": buffer_km
            })
        )

        return result

    # Process all stations
    output_fc = station_fc.map(process_station)

    return output_fc


# =====================================================
# 7. EXPORT TO GOOGLE DRIVE
# =====================================================

for year in YEARS:

    for buffer_km, radius_m in BUFFER_SIZES.items():

        result = extract_features(
            year,
            buffer_km,
            radius_m
        )

        task = batch.Export.table.toDrive(
            collection=result,
            description=f"NO2_features_{year}_{buffer_km}km",
            folder="NO2_Auxiliary_Features",
            fileNamePrefix=(
                f"aux_features_{year}_{buffer_km}km"
            ),
            fileFormat="CSV"
        )

        task.start()

        print(
            f"Export started: "
            f"{year}, {buffer_km} km"
        )

print("\nAll six export tasks have been submitted!")

