# IMPORT LIBRERIE
import os
import torch
import numpy as np
import argparse
from torch import nn
import yaml
import numpy as np
from datetime import datetime

# IMPORT FUNZIONI
from src.data_import import load_lfw
from src.plot import show_grid
from src.sampler import ReplaySampler

# PARSE LINEE DI COMANDO
parser = argparse.ArgumentParser()
parser.add_argument('--config', type=str, default='./configs/configFaces.yaml', help="Path to config file")

args = parser.parse_args()


# IMPORTA CONFIG
try:
    with open(args.config, 'r') as f:
        print(f"[INFO] Loading config from {args.config}")
        cfg = yaml.safe_load(f)
except FileNotFoundError:
    print(f"Config file {args.config} not found. Exiting.")
    raise SystemExit(1)


# CREA CARTELLE TARGET
timestamp = datetime.now().strftime("%m%d_%H%M%S")

run_dir = os.path.join("TEST_", timestamp)
plot_path = os.path.join(run_dir, "plots")
model_path = os.path.join(run_dir, "models")
os.makedirs(plot_path, exist_ok=True)
os.makedirs(model_path, exist_ok=True)


# IMPORTA DATI + PLOT ESEMPI
train_loader, test_loader, classes = load_lfw(batch_size= cfg["data"]["batchsize"],
                                              shuffle=cfg["data"]["shuffle"],
                                              class_subset=None,
                                              image_size=cfg["data"]["image_size"],
                                              test_size=cfg["data"]["test_size"],
                                              random_state=cfg["data"]["random_state"],
                                              sharpen=cfg["data"]["sharpen"],
                                              max_samples=cfg["data"]["max_samples"])

show_grid(batch= next(iter(train_loader))[0], n = 10, title= "Data examples", save_path=plot_path)

print(f"[INFO] Data loaded. Train samples: {len(train_loader.dataset)}, Test samples: {len(test_loader.dataset)}")
print(f"[INFO] image size: {cfg['data']['image_size']}, batch size: {cfg['data']['batchsize']}, test size: {cfg['data']['test_size']}, max samples: {cfg['data']['max_samples']}")

# DEFINIZIONE MODELLO

class EnergyHead(nn.Module):
    """
    A single head of the energy-based model, implemented as a CNN.

    Args:
        image_shape: shape of the input images (C, H, W)
    """

    def __init__(self, image_shape: tuple) -> None:
        super(EnergyHead, self).__init__()
        self.input_shape = image_shape

        self.conv = nn.Sequential(
            nn.Conv2d(image_shape[0], 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.fc = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

class EnergyModel(nn.Module):
    """
    Energy-based model with multiple heads, each head is a CNN that outputs an energy.

    Args:
        image_shape: shape of the input images (C, H, W)
        n_heads: number of heads in the model
    """

    def __init__(self, image_shape: tuple, n_heads: int) -> None:
        super(EnergyModel, self).__init__()
        self.n_heads = n_heads
        self.heads = nn.ModuleList([EnergyHead(image_shape) for _ in range(n_heads)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        energies = [head(x) for head in self.heads]
        return sum(energies), energies

model = EnergyModel(image_shape=(1, 64, 64), n_heads=cfg["model"]["n_heads"])
test_models, head_outputs = model(next(iter(train_loader))[0])
print(test_models)
print(head_outputs)
# CREA SAMPLER

sampler = ReplaySampler(model=EnergyModel(image_shape=(1, 64, 64), n_heads=cfg["model"]["n_heads"]),
                        img_shape=(1, 64, 64),
                        buffer_size=cfg["sampling"]["buffer_size"],
                        noise_fraction=cfg["sampling"]["noise_fraction"],
                        device=cfg["sampling"]["device"])

# TRAINING LOOP


# RISULTATI TRAINIG + SAVE MODEL


# EVALUATION LOOP


# VERIFICA ENERGIE TRAIN VS TEST


# GENERA SAMPLES TOT


# GENERA DALLE SINGOLE HEADS



