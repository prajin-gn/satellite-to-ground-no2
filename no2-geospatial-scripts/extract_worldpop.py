
import ee
import ee.batch as eebatch
import pandas as pd

# =====================================================
# 1. CONFIGURATION
# =====================================================

PROJECT_ID = "spatial-encoder-492203-j8"

INPUT_FILE = "ground_stations_2018_2019.csv"

OUTPUT_FOLDER = "NO2_WorldPop"

YEARS = [2018, 2019]

BUFFERS = {
    1: 1000,
    3: 3000,
    5: 5000
}

COLLECTION_ID = "WorldPop/GP/100m/R2025A/v1/pop"

# =====================================================
# 2. INITIALIZE EARTH ENGINE
# =====================================================

ee.Initialize(project=PROJECT_ID)

print("Earth Engine initialized!")

# =====================================================
# 3. LOAD STATIONS
# =====================================================

stations = pd.read_csv(INPUT_FILE)

stations = stations.dropna(
    subset=["lat", "lon"]
)

stations = stations.drop_duplicates(
    subset=["station", "lat", "lon"]
)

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
# 4. LOAD WORLDPOP DATA
# =====================================================

population_collection = ee.ImageCollection(
    COLLECTION_ID
).filter(
    ee.Filter.eq("country", "IND")
)

# =====================================================
# 5. EXTRACT POPULATION FEATURES
# =====================================================

def extract_population(year, buffer_km, radius_m):

    print(
        f"Preparing {year}, "
        f"{buffer_km} km extraction..."
    )

    # Select the appropriate annual image
    image_collection = population_collection.filter(
        ee.Filter.eq("year", year)
    )

    image_count = image_collection.size().getInfo()

    if image_count == 0:
        raise ValueError(
            f"No WorldPop image found for {year}"
        )

    population = (
        ee.Image(image_collection.first())
        .select("population")
    )

    # Create circular buffers around all stations
    buffered_stations = station_fc.map(
        lambda feature: ee.Feature(
            feature.geometry().buffer(radius_m),
            feature.toDictionary()
        ).set("buffer_km", buffer_km)
    )

    # Sum population counts within each buffer
    stats = population.reduceRegions(
        collection=buffered_stations,
        reducer=ee.Reducer.sum(),
        scale=100,
        tileScale=4
    )

    # Calculate population density
    def calculate_density(feature):

        feature = ee.Feature(feature)

        # Handle missing population values
        population_count = ee.Number(
            ee.Algorithms.If(
                feature.get("sum"),
                feature.get("sum"),
                0
            )
        )

        # Actual circular buffer area in km²
        area_km2 = (
            feature.geometry()
            .area(maxError=1)
            .divide(1e6)
        )

        population_density = (
            population_count.divide(area_km2)
        )

        return ee.Feature(None, {
            "station": feature.get("station"),
            "lat": feature.get("lat"),
            "lon": feature.get("lon"),
            "year": year,
            "buffer_km": buffer_km,
            "population_count": population_count,
            "population_density": population_density
        })

    return stats.map(calculate_density)


# =====================================================
# 6. EXPORT TO GOOGLE DRIVE
# =====================================================

for year in YEARS:

    for buffer_km, radius_m in BUFFERS.items():

        result = extract_population(
            year,
            buffer_km,
            radius_m
        )

        task = eebatch.Export.table.toDrive(
            collection=result,
            description=(
                f"WorldPop_{year}_{buffer_km}km"
            ),
            folder=OUTPUT_FOLDER,
            fileNamePrefix=(
                f"worldpop_{year}_{buffer_km}km"
            ),
            fileFormat="CSV",
            selectors=[
                "station",
                "lat",
                "lon",
                "year",
                "buffer_km",
                "population_count",
                "population_density"
            ]
        )

        task.start()

        print(
            f"Export submitted: "
            f"{year}, {buffer_km} km"
        )

print("\nAll six WorldPop exports submitted!")
