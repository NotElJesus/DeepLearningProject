import torch.nn as nn

class ActivityCNN(nn.Module):
    def __init__(self, dropout = 0.0):
        super().__init__()

        convLayer = nn.Conv1d(in_channels=9, out_channels=32, kernel_size=5, padding=2)
        reluLayer = nn.ReLU()
        maxPoolLayer = nn.MaxPool1d(kernel_size=2)

        secondConvLayer = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, padding=2)
        secondReluLayer = nn.ReLU()
        adaptiveAVGPoolLayer = nn.AdaptiveAvgPool1d(output_size=1)
        flattenLayer = nn.Flatten()
        dropoutLayer = nn.Dropout(p=dropout)
        linearLayer = nn.Linear(in_features=64, out_features=6)

        self.network = nn.Sequential(convLayer, reluLayer, maxPoolLayer, secondConvLayer, secondReluLayer, adaptiveAVGPoolLayer, flattenLayer, dropoutLayer, linearLayer)

    def forward(self, x):
        return self.network(x)