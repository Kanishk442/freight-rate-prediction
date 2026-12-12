# Freight Rate Prediction

Predicts posted load rates for Nov-Dec 2025 from Jan-Oct 2025 data.

## Run
Put the assessment files in `data/`: `train_test.csv`, `validation.csv`,
`validation_predictions_template.csv`, `december_chart_inputs.csv`.

```bash
python -m pip install -r requirements.txt
python src/eda.py        # data-quality findings
python src/validate.py   # time-based validation, writes outputs/
python src/predict.py    # writes validation_predictions.csv and December predictions
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## Approach
- Target: log(rate per mile), converted back to dollars.
- Model: ridge regression with splines, chosen over LightGBM and a blend on expanding-window validation.
- Key features: distance, equipment, weight, coordinates, daily market index, time trend, quarter-end ramp.
- `quote_signal` is dropped: its relationship to price flips by month and vanishes in Nov-Dec.
