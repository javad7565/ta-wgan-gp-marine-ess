# Data

Only the manifests (`v2/**/*.json`) are in this repository. The arrays (`.npz`) are attached to the [release v2.0.0](https://github.com/javad7565/ta-wgan-gp-marine-ess/releases/tag/v2.0.0).

| Folder | Content | Source |
|---|---|---|
| `v2/era5/` | S1-S8, 1994-2023: hourly wind speed (`_hourly`), 8-day windows (`_H8`), 24-day windows (`_H24`), hourly interpolated to 5 min (`_I5`) | ERA5 via the Open-Meteo archive API |
| `v2/ecmwf_ifs/` | the same sites, 2017-2023 | ECMWF IFS analysis via Open-Meteo |
| `v2/cerra/` | S5-S7, used for the quantile-mapping condition at S5 | CERRA via Open-Meteo |
| `v2/energinet/` | measured 5-min offshore production of DK1 and DK2, 2015-2025, and 2-day windows (`_M5`) | Energinet, Energi Data Service |
| `v2/phase6/` | sensitivity conditions: deck-height turbine, quantile mapping, 11-, 5- and 2-year training records | derived from the above |

The window files hold `X` (capacity factor), `y` (event labels) and the indices `idx_train`, `idx_val`, `idx_test`.

## Attribution

- **ERA5 and CERRA.** Contains modified Copernicus Climate Change Service information. Neither the European Commission nor ECMWF is responsible for any
  use of the Copernicus information or data it contains. The series were retrieved through the **Open-Meteo archive API**, not from the Copernicus Climate Data Store.
- **ECMWF IFS.** ECMWF open data (CC BY 4.0) via Open-Meteo.
- **Energinet.** Energi Data Service (www.energidataservice.dk), CC BY 4.0. The series were resampled and divided by installed capacity.

The arrays are modified: converted to normalized turbine power, cut into windows and labelled.
