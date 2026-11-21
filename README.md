# Predicting outdoor heat stress from hourly weather

This data stream mining project compares the UnimNeuron classifiers UnimSafe and UnimPA with online classifiers for Portimão and Covilhã using hourly ERA5 weather data from Open-Meteo (2016–2025). Each model predicts the current hour’s heat-stress label from earlier weather observations, then learns from the observed label.

Heat stress is defined relative to the calendar month. Each month’s temperature cutoff is the 80th percentile of work-hour observations pooled across both cities for that month in 2016 and 2017. The 12 cutoffs stay fixed during evaluation. Work hours are weekdays from 08:00 to 18:00 local time, excluding 18:00.

The models are compared across 2 different set of input features: representation A which includes 4 features: precipitation, temperature, humidity and wind speed; and representation B which adds more lagged features and moving averages of those 4 initial features which we found essential when feature engineering and feature selecting for the models performance.

## Project structure

| Path | Contents |
| --- | --- |
| `src/Final_Project_Heat_Stress.ipynb` | Main notebook for data preparation, tuning, evaluation and rule interpretation. |
| `src/*.py` | Local model and tuning code, including the UnimPA and UnimSafe implementations. |
| `data/raw/` | Cached Open-Meteo weather downloads. |
| `data/processed/` | The two city streams and their source manifest. |
| `results/` | Experiment metrics, checkpoints, confusion matrices and configuration files. Subfolders hold tables, figures and tuning experiments outputs. |
| `Old_Exploratory_Notebook_Not_Main/` | Archived exploratory notebook explaining how we got to the set of features the model currently has, optional for reproducing the final experiment. |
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

## Read the results

The notebook compares two feature sets across ten seeds (42–51), replaying each city’s stream in chronological order. The summary tables report average predictive performance, computational cost and model complexity, together with variation across seeds. The final section shows example rules from UnimPA and UnimSafe with a five-rule cap and with the cap selected during validation.

A full run refreshes the existing outputs in `results/`. Start with `results/tables/` for the comparisons and `results/figures/` for the plots.

## Project Runtime
Should take around 25-30 minutes with 32GB of RAM to run the main notebook (the only one needed to run to get the results), but the results are already pre-ran so there is
no need to run again.