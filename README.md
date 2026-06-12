# Geomap Plot Correction

This repo contains a runnable method that reads a village bundle and writes
`predictions.geojson`.

## Run

```bash
pip install -r requirements.txt
python predict.py --input input.geojson --imagery imagery.tif --boundaries boundaries.tif --output predictions.geojson
```

For the extracted starter-kit layout, the same prediction file is also available at:

```text
bhume-starter-kit/bhume-starter-kit/data/34855_vadnerbhairav_chandavad_nashik/predictions.geojson
```

## Method

The script treats `boundaries.tif` as a binary field-boundary hint layer. It:

1. Reads plot boundaries from `input.geojson` in EPSG:4326.
2. Reads GeoTIFF transform tags from `boundaries.tif` and converts coordinates
   to Web Mercator pixels.
3. Builds a distance surface from the raster boundary mask.
4. Estimates a village-wide translation that improves plot-edge alignment.
5. Searches a small local neighborhood around that global shift for each plot.
6. Marks a plot `corrected` only when the score improvement is strong and close
   to the global shift; otherwise it returns the original geometry as `flagged`.

This is intentionally conservative: it prefers a flag over a low-evidence move.
