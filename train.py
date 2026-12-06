import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
import random
from model import ActivityCNN
from sklearn.metrics import accuracy_score, f1_score
from pathlib import Path
from time import perf_counter
import pandas as pd

def trainCNN(maxEpochs = 5, patience = 8, learningRate=0.001, dropout = 0.0, seed = 42, batchSize = 64, runName = "cnnDebugging"):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    with np.load("data/cnnPrepared.npz") as data:
        normTrainSignals = data["normTrainSignals"]
        normValSignals = data["normValSignals"]
        trainLabels = data["trainLabels"]
        valLabels = data["valLabels"]

    trainSignalTensor = torch.from_numpy(normTrainSignals).float()
    valSignalTensor = torch.from_numpy(normValSignals).float()
    trainLabelsTensor = torch.from_numpy(trainLabels).long()
    valLabelsTensor = torch.from_numpy(valLabels).long()

    trainDataset = TensorDataset(trainSignalTensor, trainLabelsTensor)
    trainLoader = DataLoader(trainDataset, batch_size=batchSize, shuffle=True, num_workers=0)

    valDataset = TensorDataset(valSignalTensor, valLabelsTensor)
    valLoader = DataLoader(valDataset, batch_size=batchSize, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ActivityCNN(dropout=dropout)
    model.to(device)

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learningRate)

    resultsFolder = Path("results")
    resultsFolder.mkdir(exist_ok=True)

    checkpointsFolder = Path("checkpoints")
    checkpointsFolder.mkdir(exist_ok=True)

    bestMacroF1 = -1.0
    history = []

    epochsWithoutImprovement = 0

    bestEpoch = None
    bestAccuracy = None

    for epoch in range(maxEpochs):
        startTime = perf_counter()
        model.train()
        totalTrainLoss = 0.0

        for batchSignals, batchLabels in trainLoader:
            batchSignals = batchSignals.to(device)
            batchLabels = batchLabels.to(device)

            optimizer.zero_grad()
            outputs = model(batchSignals)
            loss = criterion(outputs, batchLabels)
            loss.backward()
            optimizer.step()
            totalTrainLoss += loss.item() * batchSignals.size(0)

        totalTrainLoss /= len(trainDataset)

        model.eval()
        totalValLoss = 0.0
        valPredictions = []
        valTargets = []

        with torch.no_grad():
            for batchSignals, batchLabels in valLoader:
                batchSignals = batchSignals.to(device)
                batchLabels = batchLabels.to(device)

                outputs = model(batchSignals)
                loss = criterion(outputs, batchLabels)
                totalValLoss += loss.item() * batchSignals.size(0)

                predictions = outputs.argmax(dim=1)
                valPredictions.append(predictions.cpu().numpy())
                valTargets.append(batchLabels.cpu().numpy())

        valPredictions = np.concatenate(valPredictions, axis=0)
        valTargets = np.concatenate(valTargets, axis=0)

        totalValLoss /= len(valDataset)

        accuracyScore = accuracy_score(valTargets, valPredictions)
        macroF1Score = f1_score(valTargets, valPredictions, average="macro", zero_division=0)

        print(f"Epoch {epoch + 1}/{maxEpochs} | Train loss: {totalTrainLoss:.4f} | "f"Val loss: {totalValLoss:.4f} | Macro-F1: {macroF1Score:.4f}")

        history.append({
            "epoch": epoch + 1,
            "trainLoss": totalTrainLoss,
            "validationLoss": totalValLoss,
            "validationAccuracy": accuracyScore,
            "validationMacroF1": macroF1Score,
            "epochSeconds": perf_counter() - startTime,
        })

        if macroF1Score > bestMacroF1:
            epochsWithoutImprovement = 0
            bestMacroF1 = macroF1Score
            bestEpoch = epoch + 1
            bestAccuracy = accuracyScore

            checkpoint = {
                "state_dict": model.state_dict(),
                "epoch": epoch + 1,
                "seed": seed,
                "validationMacroF1": macroF1Score,
                "learningRate": learningRate,
                "dropout": dropout,
                "batchSize": batchSize,
            }

            torch.save(checkpoint, checkpointsFolder / f"{runName}Best.pt")
        else:
            epochsWithoutImprovement += 1

        tableResults = pd.DataFrame(history)
        tableResults.to_csv(resultsFolder / f"{runName}History.csv", index=False)

        if epochsWithoutImprovement >= patience:
            print(f"Early Stopping after {epoch + 1} epochs.")
            break

    runSummary = {
        "runName": runName,
        "learningRate": learningRate,
        "dropout": dropout,
        "seed": seed,
        "batchSize": batchSize,
        "bestEpoch": bestEpoch,
        "bestMacroF1": bestMacroF1,
        "bestAccuracy": bestAccuracy,
        "numEpochsCompleted": len(history),
    }

    return runSummary

if __name__ == "__main__":
    trainCNN()