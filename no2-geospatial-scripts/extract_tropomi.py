
import ee
import ee.batch as eebatch
import pandas as pd

# =====================================================
# 1. CONFIGURATION
# =====================================================

PROJECT_ID = "spatial-encoder-492203-j8"

INPUT_FILE = "ground_stations_2018_2019.csv"

OUTPUT_FOLDER = "NO2_TROPOMI"

COLLECTION_ID = "COPERNICUS/S5P/OFFL/L3_NO2"

BANDS = [
    "tropospheric_NO2_column_number_density",
    "cloud_fraction"
]

# =====================================================
# 2. INITIALIZE EARTH ENGINE
# =====================================================

ee.Initialize(project="spatial-encoder-492203-j8")

print("Earth Engine initialized!")

# =====================================================
# 3. LOAD STATION COORDINATES
# =====================================================

stations = pd.read_csv(INPUT_FILE)

stations = stations.dropna(
    subset=["lat", "lon"]
)

stations = stations.drop_duplicates(
    subset=["station", "lat", "lon"]
)

station_features = []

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

    station_features.append(feature)

station_fc = ee.FeatureCollection(station_features)

print("Stations:", len(station_features))

# =====================================================
# 4. EXTRACT TROPOMI AT EACH STATION
# =====================================================

def extract_tropomi(year):

    print(f"\nPreparing {year} extraction...")

    # OFFL data starts on 28 June 2018
    if year == 2018:
        start_date = "2018-06-28"
    else:
        start_date = f"{year}-01-01"

    end_date = f"{year + 1}-01-01"

    collection = (
        ee.ImageCollection(COLLECTION_ID)
        .filterDate(start_date, end_date)
        .filterBounds(station_fc.geometry())
        .select(BANDS)
    )

    image_count = collection.size().getInfo()

    print("Available satellite images:", image_count)

    # ---------------------------------------------
    # Sample every satellite image at each station
    # ---------------------------------------------

    def sample_image(image):

        # Satellite acquisition timestamp
        acquisition_time = image.date()

        time_utc = acquisition_time.format(
            "YYYY-MM-dd HH:mm:ss",
            "UTC"
        )

        time_ist = acquisition_time.format(
            "YYYY-MM-dd HH:mm:ss",
            "Asia/Kolkata"
        )

        image_id = image.get("system:index")

        samples = image.sampleRegions(
            collection=station_fc,
            properties=[
                "station",
                "lat",
                "lon"
            ],
            scale=1113.2,
            geometries=False,
            tileScale=4
        )

        # Attach acquisition information
        def add_metadata(feature):

            return feature.set({
                "satellite_time_utc": time_utc,
                "satellite_time_ist": time_ist,
                "satellite_time_millis": image.get(
                    "system:time_start"
                ),
                "image_id": image_id
            })

        return samples.map(add_metadata)

    # Convert image samples into one FeatureCollection
    sampled = ee.FeatureCollection(
        collection.map(sample_image).flatten()
    )

    return sampled


# =====================================================
# 5. EXPORT EACH YEAR
# =====================================================

for year in [2018, 2019]:

    result = extract_tropomi(year)

    task = eebatch.Export.table.toDrive(
        collection=result,
        description=f"TROPOMI_NO2_{year}",
        folder=OUTPUT_FOLDER,
        fileNamePrefix=f"tropomi_no2_{year}",
        fileFormat="CSV"
    )

    task.start()

    print(f"Export submitted for {year}!")

print("\nBoth export tasks submitted.")
