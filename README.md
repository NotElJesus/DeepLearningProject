# Human Activity Recognition

Compare logistic regression on 561 engineered features with a small 1D CNN on nine-channel signal windows from the
original UCI HAR dataset.

## Data

Extract the original UCI Har dataset into: `data/UCI HAR Dataset`

Dataset: [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

Download and extract the dataset so that `train/` and `test/` are inside `data/UCI HAR Dataset/`.

## Environment Setup

This is how it was set up to run for my computer, adjust accordingly to work on your system. 

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

## Run

Run the complete workflow from the project root with the venv active:

```powershell
python main.py all
```

`main.py all` prepares the data, fits the logistic regression baseline, tunes the CNN, repeats the selected CNN configuration across five seeds, evaluates both models, runs the analysis, and saves the figures. Training can take time.

To rerun one stage, replace `all` with one of these stage names:

| Stage      | What it does                                                                                |
|------------|---------------------------------------------------------------------------------------------|
| `prepare`  | Creates the participant-separated training and validation split and normalizes CNN signals. |
| `baseline` | Evaluates six logistic regression configurations and saves the selected pipeline.           |
| `tune`     | Evaluates the CNN learning-rate and dropout configurations.                                 |
| `seeds`    | Trains the selected CNN configuration with five predefined seeds.                           |
| `evaluate` | Evaluates the saved models on the test set and saves predictions and metrics.               |
| `analyze`  | Runs the bootstrap comparison, per-activity analysis, and confusion-matrix analysis.        |
| `plot`     | Creates the saved figures from the analysis results.                                        |
| `all`      | Runs all seven stages above in order.                                                       |

For example, `python main.py evaluate` reruns only test evaluation. Use `python main.py analyze` and `python main.py plot` to regenerate the analysis files and figures without retraining.

`train.py` runs a short CNN debugging configuration when executed directly. It is not part of the reproduction sequence above.

