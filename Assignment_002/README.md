# SWE6302 Assessment 002

This portfolio uses real electricity totals supplied by Greek households from past bills. The attached workbook was byte-identical to the [researchers' figshare release](https://doi.org/10.6084/m9.figshare.21867933), published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cite [Mischos et al. (2023)](https://doi.org/10.1016/j.dib.2023.109232) when reusing the data.

`greek_billing_source.csv` is a selected-column transcription of that workbook. It retains 186 populated source rows and the fields needed to derive features or check duplicate billing intervals. It excludes postcode, income and other unused survey attributes. The paper reports 188 records and 104 households. The workbook contains 186 populated rows and 113 distinct household IDs. Processing removes four duplicates, one missing electricity total and one missing weather record, leaving 180 bills from 113 IDs.

| Assignment concept | Source and transformation |
| --- | --- |
| Floor area and occupants | Household m2 and Occupants |
| Outdoor weather | Separate HDD and CDD, each multiplied by 30 and divided by bill days. Mean outdoor temperature is unavailable |
| Appliance count | Unavailable |
| Energy management | Reported smart-plug use frequency, a behavioural proxy |
| Electricity target | Billed kWh multiplied by 30 and divided by bill days. This is a 30-day equivalent |

From the repository root:

```powershell
python -m pip install -r requirements.txt
python -X utf8 Assignment_002/energy_analysis.py
```

The script creates the modelling CSV, prints the first 20 mapped rows, and writes charts, grid results, held-out predictions and metrics to `results`. Validation and holdout are grouped by household. Grid scores follow scikit-learn's negative RMSE convention.

Replace the student ID placeholder in the Word header before submitting.
