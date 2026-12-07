# SWE6302 Assessment 002

The analysis uses [Fathima0302's Electricity Consumption Prediction Dataset, version 1](https://www.kaggle.com/datasets/fathima0302/electricity-consumption-prediction-dataset), accessed 1 December 2026. Kaggle lists the source under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The source CSV transcription and derived CSV are shared under the same license. The data card does not document meter provenance or specify temperature and target units.

`kaggle_electricity_consumption_raw.csv` is a values-only CSV export of the ElectricityData worksheet in `electricity_consumption_dataset_20000.xlsx`. To obtain the original workbook, use the dataset page or Kaggle dataset download for `fathima0302/electricity-consumption-prediction-dataset`. The included CSV's SHA-256 is `91d43e2c87fcb8e157929b40bf91771dd7bafc138867b7d658ac8d5bc77ccbf0`.

| Assignment field | Kaggle source and transformation |
| --- | --- |
| House_Size_m2 | House_Area_sqft × 0.09290304, rounded to four decimals |
| Num_Occupants | Family_Members |
| Avg_Temperature_C | Average_Temperature, assumed °C. Averaging period unspecified |
| Num_Appliances | Sum of air conditioners, refrigerators, washing machines, TVs, computers, water heaters and ceiling fans |
| Energy_Saving | Solar_Panels, a Yes/No equipment proxy. LED presence is constant |
| Monthly_Consumption_kWh | Monthly_Electricity_Consumption, assumed kWh. Gross/net definition unspecified |

From the repository root:

```powershell
python -m pip install -r requirements.txt
python -X utf8 Assignment_002/energy_analysis.py
```

The analysis maps the input into `energy_consumption_dataset.csv`, prints schema checks and a 20-row preview, and recreates the charts, validation results, test metrics and predictions in `results`. Prediction indices are zero-based CSV row indices. Grid-search scores use scikit-learn's negative RMSE convention.

Replace the student ID placeholder in the Word header before submitting.
