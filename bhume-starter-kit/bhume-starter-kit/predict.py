import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt


WEB_MERCATOR_RADIUS = 6378137.0
MAX_LATITUDE = 85.05112878


def clamp(value, low, high):
    return max(low, min(high, value))


def lonlat_to_mercator(lon, lat):
    lat = clamp(lat, -MAX_LATITUDE, MAX_LATITUDE)
    x = WEB_MERCATOR_RADIUS * math.radians(lon)
    y = WEB_MERCATOR_RADIUS * math.log(math.tan(math.pi / 4.0 + math.radians(lat) / 2.0))
    return x, y


def mercator_to_lonlat(x, y):
    lon = math.degrees(x / WEB_MERCATOR_RADIUS)
    lat = math.degrees(2.0 * math.atan(math.exp(y / WEB_MERCATOR_RADIUS)) - math.pi / 2.0)
    return lon, lat


class GeoTiffGrid:
    def __init__(self, path):
        image = Image.open(path)
        tags = image.tag_v2
        tiepoint = tags[33922]
        pixel_scale = tags[33550]

        self.array = np.asarray(image)
        self.height, self.width = self.array.shape[:2]
        self.origin_x = float(tiepoint[3])
        self.origin_y = float(tiepoint[4])
        self.pixel_x = float(pixel_scale[0])
        self.pixel_y = float(pixel_scale[1])

    def lonlat_to_pixel(self, lon, lat):
        x, y = lonlat_to_mercator(lon, lat)
        col = (x - self.origin_x) / self.pixel_x
        row = (self.origin_y - y) / self.pixel_y
        return col, row

    def pixel_to_lonlat(self, col, row):
        x = self.origin_x + col * self.pixel_x
        y = self.origin_y - row * self.pixel_y
        return mercator_to_lonlat(x, y)

    def translate_lonlat(self, lon, lat, dx_pixels, dy_pixels):
        col, row = self.lonlat_to_pixel(lon, lat)
        return self.pixel_to_lonlat(col + dx_pixels, row + dy_pixels)


def iter_rings(geometry):
    for polygon in geometry.get("coordinates", []):
        for ring in polygon:
            yield ring


def iter_outer_rings(geometry):
    for polygon in geometry.get("coordinates", []):
        if polygon:
            yield polygon[0]


def sample_ring_pixels(ring, grid, step_pixels):
    if len(ring) < 2:
        return []

    pixels = [grid.lonlat_to_pixel(point[0], point[1]) for point in ring]
    samples = []
    for (x1, y1), (x2, y2) in zip(pixels, pixels[1:]):
        length = math.hypot(x2 - x1, y2 - y1)
        count = max(1, int(length / step_pixels))
        for index in range(count):
            fraction = index / count
            samples.append((x1 + (x2 - x1) * fraction, y1 + (y2 - y1) * fraction))
    return samples


def score_samples(samples, distance_surface, dx_pixels, dy_pixels):
    if len(samples) == 0:
        return 0.0, 0.0

    height, width = distance_surface.shape
    shifted = samples + np.array([dx_pixels, dy_pixels], dtype=np.float32)
    cols = np.rint(shifted[:, 0]).astype(np.int32)
    rows = np.rint(shifted[:, 1]).astype(np.int32)
    valid = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
    if not np.any(valid):
        return 0.0, 0.0

    distances = distance_surface[rows[valid], cols[valid]]
    score = float(np.mean(np.exp(-distances / 2.5)))
    return score, float(np.mean(valid))


def search_shift(samples, distance_surface, center=(0, 0), broad=False):
    best_score, best_valid = score_samples(samples, distance_surface, center[0], center[1])
    best = {"score": best_score, "valid": best_valid, "dx": int(center[0]), "dy": int(center[1])}

    stages = [(8, 96), (4, 24), (2, 8), (1, 4)] if broad else [(3, 18), (1, 5)]
    for step, span in stages:
        center_x = best["dx"]
        center_y = best["dy"]
        for dy in range(center_y - span, center_y + span + 1, step):
            for dx in range(center_x - span, center_x + span + 1, step):
                score, valid = score_samples(samples, distance_surface, dx, dy)
                if valid >= 0.85 and score > best["score"]:
                    best = {"score": score, "valid": valid, "dx": dx, "dy": dy}
    return best


def translate_geometry(geometry, grid, dx_pixels, dy_pixels):
    translated_polygons = []
    for polygon in geometry["coordinates"]:
        translated_rings = []
        for ring in polygon:
            translated_ring = []
            for point in ring:
                lon, lat = grid.translate_lonlat(point[0], point[1], dx_pixels, dy_pixels)
                translated_ring.append([round(lon, 8), round(lat, 8)])
            translated_rings.append(translated_ring)
        translated_polygons.append(translated_rings)

    return {"type": geometry["type"], "coordinates": translated_polygons}


def estimate_global_shift(features, grid, distance_surface):
    samples = []
    stride = max(1, len(features) // 300)
    for feature in features[::stride]:
        for ring in iter_outer_rings(feature["geometry"]):
            samples.extend(sample_ring_pixels(ring, grid, step_pixels=8))

    sample_array = np.asarray(samples, dtype=np.float32)
    baseline, _ = score_samples(sample_array, distance_surface, 0, 0)
    best = search_shift(sample_array, distance_surface, broad=True)
    best["baseline"] = baseline
    return best


def confidence_from_alignment(baseline, local, global_shift):
    improvement = local["score"] - baseline
    shift_delta = math.hypot(local["dx"] - global_shift["dx"], local["dy"] - global_shift["dy"])

    improvement_term = min(1.0, max(0.0, improvement / 0.35))
    score_term = min(1.0, max(0.0, local["score"] / 0.85))
    consistency_term = min(1.0, max(0.0, 1.0 - shift_delta / 8.0))
    validity_term = min(1.0, max(0.0, (local["valid"] - 0.85) / 0.15))

    confidence = (
        0.32
        + 0.28 * improvement_term
        + 0.18 * score_term
        + 0.16 * consistency_term
        + 0.06 * validity_term
    )
    return min(0.95, max(0.35, confidence))


def build_prediction(feature, grid, distance_surface, global_shift):
    samples = []
    for ring in iter_outer_rings(feature["geometry"]):
        samples.extend(sample_ring_pixels(ring, grid, step_pixels=5))

    sample_array = np.asarray(samples, dtype=np.float32)
    baseline, valid = score_samples(sample_array, distance_surface, 0, 0)
    local = search_shift(
        sample_array,
        distance_surface,
        center=(global_shift["dx"], global_shift["dy"]),
        broad=False,
    )

    shift_distance = math.hypot(local["dx"], local["dy"])
    global_distance = math.hypot(global_shift["dx"], global_shift["dy"])
    improvement = local["score"] - baseline
    relative_gain = improvement / max(0.001, baseline)
    close_to_global = math.hypot(local["dx"] - global_shift["dx"], local["dy"] - global_shift["dy"]) <= 8

    credible = (
        valid >= 0.90
        and local["valid"] >= 0.90
        and global_distance >= 2.0
        and shift_distance <= 45.0
        and improvement >= 0.025
        and relative_gain >= 0.08
        and close_to_global
    )

    properties = {
        "plot_number": feature["properties"]["plot_number"],
        "status": "corrected" if credible else "flagged",
        "method_note": (
            "Boundary-mask edge alignment; translated geometry by "
            f"dx={local['dx']} px, dy={local['dy']} px; "
            f"edge score {baseline:.3f}->{local['score']:.3f}."
        ),
    }

    if credible:
        properties["confidence"] = round(confidence_from_alignment(baseline, local, global_shift), 3)
        geometry = translate_geometry(feature["geometry"], grid, local["dx"], local["dy"])
    else:
        geometry = feature["geometry"]

    return {"type": "Feature", "properties": properties, "geometry": geometry}


def run(input_path, imagery_path, boundaries_path, output_path):
    with open(input_path, "r", encoding="utf-8") as source:
        input_geojson = json.load(source)

    imagery_present = Path(imagery_path).exists()
    if imagery_present:
        with Image.open(imagery_path) as image:
            imagery_size = image.size
    else:
        imagery_size = None

    grid = GeoTiffGrid(boundaries_path)
    boundary_mask = grid.array > 0
    distance_surface = distance_transform_edt(~boundary_mask).astype(np.float32)

    features = input_geojson["features"]
    global_shift = estimate_global_shift(features, grid, distance_surface)

    predictions = [
        build_prediction(feature, grid, distance_surface, global_shift)
        for feature in features
    ]

    output_geojson = {"type": "FeatureCollection", "features": predictions}

    with open(output_path, "w", encoding="utf-8") as target:
        json.dump(output_geojson, target, separators=(",", ":"))
        target.write("\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Correct plot boundaries using raster boundary alignment.")
    parser.add_argument("--input", default="input.geojson", help="Input plot GeoJSON path")
    parser.add_argument("--imagery", default="imagery.tif", help="Imagery GeoTIFF path")
    parser.add_argument("--boundaries", default="boundaries.tif", help="Boundary mask GeoTIFF path")
    parser.add_argument("--output", default="predictions.geojson", help="Output prediction GeoJSON path")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(Path(args.input), Path(args.imagery), Path(args.boundaries), Path(args.output))
