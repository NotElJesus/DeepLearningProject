import argparse

from analysis import analyzeModels
from data import prepareData
from baseline import lrBaseline
from experiments import tuneCNN, repeatBestCNN
from evaluate import evaluateModels
from plots import plotData

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "baseline", "tune", "seeds", "evaluate", "analyze", "plot", "all"])
    args = parser.parse_args()

    if args.stage == "prepare":
        prepareData()
    elif args.stage == "baseline":
        lrBaseline()
    elif args.stage == "tune":
        tuneCNN()
    elif args.stage == "seeds":
        repeatBestCNN()
    elif args.stage == "evaluate":
        evaluateModels()
    elif args.stage == "analyze":
        analyzeModels()
    elif args.stage == "plot":
        plotData()
    elif args.stage == "all":
        prepareData()
        lrBaseline()
        tuneCNN()
        repeatBestCNN()
        evaluateModels()
        analyzeModels()
        plotData()

if __name__ == "__main__":
    main()