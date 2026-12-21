# PhysioNet 2026 · Gated attention and random forest

Ivan Habib’s version of the [2026 Challenge entry](../) combines predictions from 30-second sleep epochs with a whole-night random forest. The [model](team_code.py) implements its own feature processing. [mil_features.py](mil_features.py) is a separate feature extractor and is not imported by the model.

See the [original architecture](../docs/model-architecture.md) for the shared design.

## Run this version

From the root of the sleep EEG repository, use a fresh Python environment and run the following commands. Replace the data paths with directories containing authorized Challenge recordings. Use separate output folders for the two implementations.

```sh
cd physionet-2026/mil
python -m pip install -r requirements.txt
python train_model.py -d /path/to/training_data -m model
python run_model.py -d /path/to/holdout_data -m model -o holdout_outputs
```

If the holdout has labels, score the two CSV files separately from training.

```sh
python evaluate_model.py -d /path/to/holdout_data/demographics.csv -o holdout_outputs/demographics.csv
```

The [original template instructions](UPSTREAM_README.md) describe the Challenge example and its data format. The [license](LICENSE) is included here.
