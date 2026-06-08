import random
from io import BytesIO
import numpy as np
import pyproj
import rasterio

def sample_raster_data_argentina(mapbiomas_raster_bytes, interval=40):
    """
    Sub-samples MapBiomas raster data and transforms coordinates to EPSG:4326.
    Uses a higher interval (40-50) to avoid cluster timeouts in the Free Edition.
    """
    with rasterio.io.MemoryFile(BytesIO(mapbiomas_raster_bytes)) as memfile:
        with memfile.open() as dataset:
            data = dataset.read(1)

            # Systematic random sampling using the specified interval
            start = random.randint(0, interval - 1)
            sampled_data = data[start::interval, start::interval]

            # Extract row and column grids for sampled pixels
            rows, cols = np.mgrid[start:data.shape[0]:interval, start:data.shape[1]:interval]
            x, y = np.array(dataset.xy(rows, cols))

            # Coordinate Transformer: From native raster CRS to EPSG:4326 (Geographic)
            transformer = pyproj.Transformer.from_crs(dataset.crs, rasterio.CRS.from_epsg(4326), always_xy=True)
            longitudes, latitudes = transformer.transform(x.ravel(), y.ravel())
            
            longitude_matrix = longitudes.reshape(x.shape)
            latitude_matrix = latitudes.reshape(y.shape)           
            
            return sampled_data, longitude_matrix, latitude_matrix