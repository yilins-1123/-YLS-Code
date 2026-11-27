# 01-eVTOL-Enabled Medical Resource Allocation - A* Routing and NSGA-II Optimization of a Provincial Air–Ground Network (Jiangsu, China)

This research project simulates eVTOL routes for medical logistics across Jiangsu and uses NSGA-II to explore trade-offs in siting ground facilities. The five scenarios cover emergency transfers, routine transfers, specialist dispatch, blood delivery and vaccine distribution.

| Directory | Contents |
| --- | --- |
| trajectory_routing | Five A* entry points, the Jiangsu elevation model, airspace layers and origin–destination inputs |
| trajectory_routing/eVTOL_trajectories | Per-route coordinate CSVs, summaries, available Shapefile exports and export scripts |
| facility_siting | NSGA-II scripts, input tables and saved scenario results |
| preprocessing | Geographic cleaning and origin–destination preparation scripts |

## Airspace layers

- airport_no_fly_zones.shp contains airport no-fly zones.
- general_aviation_airport_no_fly_zones.shp contains general aviation airport no-fly zones.

Keep each Shapefile with its matching sidecar files.

## Saved trajectories

| Scenario | Coordinate CSVs |
| --- | ---: |
| Emergency transfer | 3,003 |
| Routine transfer | 3,003 |
| Specialist dispatch | 1,094 |
| Blood delivery | 189 |
| Vaccine distribution | 39 |
| Total | 7,328 |

The package contains saved simulation outputs without the bulk SVG renderings. CSV filenames, columns and values retain their original form.

## Running the scripts

Use a Python environment with NumPy, pandas, SciPy, matplotlib, Shapely, GeoPandas, Rasterio and DEAP. Run each A* script from trajectory_routing and each NSGA-II script from facility_siting so relative paths resolve. Review the input and output paths in the preprocessing and GIS export utilities before rerunning them. Some original comments, runtime messages and data-schema literals remain in Chinese.
