from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
import numpy as np
import json

DATA_ROOT = Path("data") / "UCI HAR Dataset"

SIGNAL_NAMES = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
]

def loadSplit(split : str = "train"):
    if split not in {"train", "test"}:
        raise ValueError("Split must be 'train' or 'test'")

    SPLIT_DIR = DATA_ROOT / split
    features = np.loadtxt(SPLIT_DIR / f"X_{split}.txt")
    labels = np.loadtxt(SPLIT_DIR / f"y_{split}.txt", dtype=np.int64) - 1
    subjects = np.loadtxt(SPLIT_DIR / f"subject_{split}.txt", dtype=np.int64)
    signalArrays = [np.loadtxt(SPLIT_DIR / "Inertial Signals" / f"{name}_{split}.txt", dtype=np.float32) for name in SIGNAL_NAMES]
    signals = np.stack(signalArrays, axis=1)

    assert features.shape == (len(labels), 561)
    assert signals.shape == (len(labels), 9, 128)
    assert subjects.shape == labels.shape
    assert set(np.unique(labels)) == set(range(6))
    assert np.isfinite(features).all()
    assert np.isfinite(signals).all()

    return features, signals, labels, subjects

def createSplit(features, labels, subjects):
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

    trainIndices, valIndices = next(splitter.split(features, labels, groups=subjects))

    assert set(subjects[trainIndices]).isdisjoint(set(subjects[valIndices]))
    assert set(np.unique(labels[trainIndices])) == set(range(6))
    assert set(np.unique(labels[valIndices])) == set(range(6))

    testSubjects = np.loadtxt(DATA_ROOT / "test" / "subject_test.txt", dtype=np.int64)

    assert set(testSubjects).isdisjoint(set(subjects[trainIndices]))
    assert set(testSubjects).isdisjoint(set(subjects[valIndices]))

    return trainIndices, valIndices

def normalizeSignals(trainSignals, valSignals):
    channelMean = np.mean(trainSignals, axis=(0, 2), keepdims=True)
    channelSTD = np.maximum(np.std(trainSignals, axis=(0, 2), keepdims=True), 1e-8)

    normalizedTrainSignals = (trainSignals - channelMean) / channelSTD
    normalizedValSignals = (valSignals - channelMean) / channelSTD

    return normalizedTrainSignals, normalizedValSignals, channelMean, channelSTD

def prepareData():
    features, signals, labels, subjects = loadSplit()

    print("Features:", features.shape)
    print("Signals:", signals.shape, signals.dtype)
    print("Labels:", labels.shape, np.unique(labels))
    print("Participants:", np.unique(subjects))

    trainIndices, valIndices = createSplit(features, labels, subjects)

    print("Train participant IDs: ", np.unique(subjects[trainIndices]))
    print("Validation participant IDs: ", np.unique(subjects[valIndices]))

    print("Train number of windows: ", len(trainIndices))
    print("Validation number of windows: ", len(valIndices))

    trainSignals = signals[trainIndices]
    valSignals = signals[valIndices]

    normTrainSignals, normValSignals, mean, std = normalizeSignals(trainSignals, valSignals)

    resultsFolder = Path("results")
    dataFolder = Path("data")
    resultsFolder.mkdir(exist_ok = True)

    np.savez(resultsFolder / "splitIndices.npz", trainIndices=trainIndices, valIndices=valIndices)

    splitSummary = {
                    "randomSeed": 42,
                    "validationFrac": 0.2,
                    "trainParticipantID": np.unique(subjects[trainIndices]).tolist(),
                    "valParticipantID": np.unique(subjects[valIndices]).tolist(),
                    "trainWindowCount": len(trainIndices),
                    "valWindowCount": len(valIndices) }

    with open(resultsFolder / "splitSummary.json", "w") as file:
        json.dump(splitSummary, file, indent=2)

    np.savez(dataFolder / "cnnPrepared.npz", normTrainSignals=normTrainSignals, normValSignals=normValSignals, trainLabels=labels[trainIndices], valLabels=labels[valIndices], mean=mean, std=std)

if __name__ == "__main__":
    prepareData()