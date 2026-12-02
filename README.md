# Predicting high-temperature working hours from hourly weather

This data stream mining project compares the UnimNeuron classifiers UnimSafe and UnimPA with online classifiers for Portimão and Covilhã using hourly ERA5 weather data from Open-Meteo (2016–2025). Each model predicts whether the current working hour is a high-temperature event from earlier weather observations, then learns from the observed label.

An event is defined relative to the calendar month. Each month’s temperature cutoff is the 80th percentile of work-hour observations pooled across both cities for that month in 2016 and 2017. The 12 cutoffs stay fixed during evaluation. Work hours are weekdays from 08:00 to 18:00 local time, excluding 18:00. The assigned "heat stress" event is approximated by temperature alone; the data contain no physiological or exposure measurements.

The models are compared on two sets of input features. Representation A has 5 features: the previous hour’s temperature, humidity, precipitation and wind speed, plus T(t−1) − q(month), the previous hour’s temperature minus the frozen threshold of the target hour’s month. Representation B adds 7 features: the one-hour temperature change, six-hour temperature mean and standard deviation, six-hour humidity mean, rainy hours in the past 24 hours, and the hour of day (sine and cosine).

## Project structure

| Path | Contents |
| --- | --- |
| `src/Final_Project_Heat_Stress.ipynb` | Main notebook for data preparation, evaluation, seasonal analysis, rule-budget tuning and rule interpretation. |
| `src/ENF_UnimNeuron_PA.py`, `src/ENF_UnimNeuron_Safe.py` | The original UnimPA and UnimSafe implementations. |
| `src/stream_features.py` | Label and feature construction used by the notebook and the tests. |
| `tests/` | Leakage test: changing the current temperature changes the label, never the predictors. |
| `data/raw/` | Cached Open-Meteo weather downloads. |
| `data/processed/` | The two city streams and their source manifest. |
| `results/` | Experiment metrics, checkpoints, confusion matrices and configuration files. Subfolders hold tables and figures. |
| `Old_Exploratory_Notebook_Not_Main/` | Archived exploratory notebook explaining how we got to the set of features the model currently has, optional for reproducing the final experiment. |
| `Overleaf/` | Editable LaTeX source files for the IEEE report. |
| `Overleaf.zip` | Packaged report source, ready to upload to Overleaf as a project. |
| `Report.pdf` | Compiled IEEE report with the methods, results and conclusions. |
| `requirements.txt` | Python dependencies. |

## Run the experiment

1. From the project root, create a virtual environment with Python 3.10 or newer.

   ```sh
   python -m venv .venv
   ```

2. Activate it with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS/Linux.
3. Install the dependencies and open the main notebook.

   ```sh
   python -m pip install -r requirements.txt
   python -m notebook src/Final_Project_Heat_Stress.ipynb
   ```

4. Select the virtual environment’s Python kernel and choose **Restart Kernel and Run All Cells**. In VS Code, open the same notebook, select the same kernel and choose **Run All**. Leave `FORCE_DOWNLOAD = False` to reuse cached data. Missing raw files require internet access.

To run the whole notebook from the command line instead:

```sh
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 src/Final_Project_Heat_Stress.ipynb
```

## Run the tests

```sh
python -m pip install pytest
python -m pytest tests
```

## Read the results

The notebook compares two feature sets across ten seeds (42–51), replaying each city’s stream in chronological order. The summary tables report average predictive performance, seasonal performance, computational cost and model complexity, together with variation across seeds. The final section shows example rules from UnimPA and UnimSafe with a five-rule cap and with the cap selected during validation.

A full run refreshes the existing outputs in `results/`. Start with `results/tables/` for the comparisons and `results/figures/` for the plots.

## Project Runtime
The main notebook (the only one needed to reproduce the results) takes about 60 minutes. The results are already included, so there is no need to run it again.
