# I-94 Departure Planner

If I can leave at 4, 5, or 6 p.m., which hour is likely to be less busy? This portfolio prototype compares candidate hours on one westbound I-94 segment between Minneapolis and St. Paul. A second tab replays a held-out day and shows what the models got right or wrong.

**Historical demonstration only.** It estimates vehicle counts at a single sensor. It does not predict travel times, cover alternate routes, or provide live traffic or navigation advice.

## How it works

1. **Prepare the data.** Download the [UCI Metro Interstate Traffic Volume dataset](https://archive.ics.uci.edu/dataset/492/metro%2Binterstate%2Btraffic%2Bvolume), validate the two input fields, and consolidate repeated timestamps to one row per hour. If duplicate rows disagree, retain the median count and report the number of affected hours. Missing hours are not treated as zero.
2. **Train and compare.** Fit a weekday-and-hour average and a small TensorFlow/Keras neural network. The network learns from calendar features available ahead of time. The model comparison is chronological: through 2016 for training, 2017 for validation, and available 2018 hours for testing. The winner is picked on validation MAE before evaluating the test set.
3. **Serve a replay.** The dashboard reads saved predictions, so the serving container needs neither TensorFlow nor a GPU. It calls a near tie when the gap between the top two options is no greater than the selected model's validation MAE. That is a practical warning, not a confidence interval.
4. **Explain the decision.** The explanation works offline by default. If a local Ollama model is enabled, it can choose one of three explanation focuses. App code still generates the final numbers, recommendation, and caveat. The LLM cannot choose the departure time or invent a cause.

The first version intentionally excludes observed weather and same-hour traffic as inputs. Those measurements would not be available at prediction time. It also does not use the dataset's holiday text as an all-day holiday flag.

## Results from one reproducible run

| Full held-out period: Jan–Sep 2018 (6,533 observed hours) | MAE (vehicles/hour) | RMSE (vehicles/hour) |
| --- | ---: | ---: |
| Same-weekday, same-hour average | 272.9 | 473.1 |
| Keras calendar model | **250.1** | **469.2** |

The Keras model improved MAE by **8.4%** in this run. RMSE moved much less, so big misses still matter. The input file contained 48,204 rows; 40,575 distinct hours remained after consolidating 7,629 repeated rows. The bundled dashboard includes a small replay sample; the scores above use the full test period.

## Run it

Requires Python 3.12. From an activated virtual environment, start with the bundled replay (no training or dataset download needed):

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py --browser.gatherUsageStats=false
```

To retrain and get every available held-out day:

```bash
python -m pip install -r requirements-train.txt
python train.py
python -m pytest -q
python -m streamlit run app.py --browser.gatherUsageStats=false
```

Open the local Streamlit URL, select a replay date, and choose at least two hours. Use **Forecast vs. actual** to compare observed counts against both models. Training writes the model, replay predictions, and an evaluation report to `artifacts/`. If your network blocks the download, pass `--data /path/to/Metro_Interstate_Traffic_Volume.csv.gz` to `train.py`.

Optional LLM: run [Ollama](https://docs.ollama.com/api/chat) locally on port 11434 and set `OLLAMA_MODEL` to the name of a model already installed there. Then restart Streamlit and try **Add context with a local LLM**. No API key, cloud LLM, or user data is required. The container recipe serves the replay without Ollama.

## Engineering checks

- Unit tests cover timestamp cleanup, strict chronological splitting, calendar features, recommendation logic, and the local LLM response contract with a mocked server.
- A Streamlit test checks both the default forecast and the case where a user chooses too few hours.
- GitHub Actions is configured to run those tests on pushes and pull requests. A full training run is separate from PR checks so that ordinary tests do not depend on an external dataset download.
- To build a serving image with the bundled replay: `docker build -t i94-planner .` and `docker run --rm -p 8501:8501 i94-planner`. No public deployment is part of this repository.

Dataset credit: Hogue, J. (2019), [*Metro Interstate Traffic Volume*](https://doi.org/10.24432/C5X60B), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original data was collected by the Minnesota Department of Transportation. The bundled replay samples observed hourly counts, consolidates duplicate timestamps, and adds predictions. No private or employer data is included.
