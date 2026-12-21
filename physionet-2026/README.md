# Predicting cognitive impairment from overnight sleep recordings

Our [PhysioNet Challenge 2026](https://physionetchallenges.org/2026/) entry combines two predictions for each patient. A gated attention model weights 30-second sleep epochs. A stacked ensemble uses measurements from the whole night. We use out-of-fold predictions to choose the weight of each model in the final probability.

[Model code](team_code.py) · [Methods](docs/METHOD_SUMMARIES.md) · [Architecture](docs/architecture_plan.md) · [Proposed extensions](docs/architecture_updated_plan.md) · [License](LICENSE)

Ivan Habib’s [alternative implementation](mil/) pairs gated attention with a random forest. Give each version its own environment, model directory and output directory.

## Train and predict

Start in `physionet-2026/` with a fresh Python environment. Use authorized [Challenge data](https://physionetchallenges.org/2026/#data) and replace the two input paths below. Training requires labels. Prediction can run without them.

```sh
python -m pip install -r requirements.txt
python train_model.py -d /path/to/training_data -m model
python run_model.py -d /path/to/holdout_data -m model -o holdout_outputs
```

## Score a labeled holdout

Both inputs to [the evaluator](evaluate_model.py) are CSV files. It matches patients by `BDSPPatientID`. Keep the labeled file separate from the predictions.

```sh
python evaluate_model.py -d /path/to/holdout_data/demographics.csv -o holdout_outputs/demographics.csv -s scores.txt
```

Omit `-s scores.txt` to print AUROC, AUPRC, accuracy and F1.

## Docker

Build from this directory before adding any recordings. The [Dockerfile](Dockerfile) copies the build context into the image. Keep patient data outside the repository and mount it at runtime.

```sh
docker build -t sleep-psg .
mkdir -p model holdout_outputs
docker run --rm -it \
  -v /path/to/training_data:/data/train:ro \
  -v /path/to/holdout_data:/data/holdout:ro \
  -v "$PWD/model:/challenge/model" \
  -v "$PWD/holdout_outputs:/challenge/holdout_outputs" sleep-psg bash
```

Inside the container, use the training and prediction commands above with `/data/train` and `/data/holdout` as input paths.

## Challenge interface

The [official template](https://github.com/physionetchallenges/python-example-2026) supplies the training, prediction and helper scripts. Keep those files at the entry root and preserve the signatures of `train_model`, `load_model` and `run_model` in `team_code.py`. Channel names come from [channel_table.csv](channel_table.csv).
