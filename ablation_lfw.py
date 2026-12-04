# IMPORT LIBRERIE
import os
import torch
import numpy as np
import argparse
from torch import nn
import yaml
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt

# IMPORT FUNZIONI
from src.data_import import load_lfw, load_fashion_mnist
from src.plot import show_grid, plot_traininfo, compare_real_fake, compare_dist_train_test
from src.sampler import ReplaySampler
from src.trainer import train_full_model
from src.gradient_inspect import synthetize_image_from_head

# PIGLIA IL DEVICE
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(
    f"CURRENTLY USING: {str(device).capitalize()}"
    + (" :) " if torch.cuda.is_available() else "")
)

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

# DUMP CONFIGURAZIONE YAML
config_dump_path = os.path.join(run_dir, "config.yaml")

with open(config_dump_path, 'w') as f:
    yaml.safe_dump(
        cfg,
        f,
        default_flow_style=False,
        sort_keys=False,
        allow_unicode=True
    )

print(f"[INFO] Configuration saved to {config_dump_path}")

# IMPORTA DATI + PLOT ESEMPI
train_loader, test_loader, classes = load_lfw(batch_size= cfg["data"]["batchsize"],
                                               shuffle=cfg["data"]["shuffle"],
                                               class_subset=None,
                                               image_size=cfg["data"]["image_size"],
                                               test_size=cfg["data"]["test_size"],
                                               random_state=cfg["data"]["random_state"],
                                               sharpen=cfg["data"]["sharpen"],
                                               max_samples=cfg["data"]["max_samples"])

# train_loader, test_loader = load_fashion_mnist(batch_size=cfg["data"]["batchsize"],
#                                                shuffle= cfg["data"]["shuffle"], class_subset= [3])


img_shape = (1, 64, 64)
show_grid(batch= next(iter(train_loader))[0], n = 10, title= "Data examples", save_path=plot_path)

print(f"[INFO] Data loaded. Train samples: {len(train_loader.dataset)}, Test samples: {len(test_loader.dataset)}")
print(f"[INFO] image size: {cfg['data']['image_size']}, batch size: {cfg['data']['batchsize']}, test size: {cfg['data']['test_size']}, max samples: {cfg['data']['max_samples']}")

# DEFINIZIONE MODELLO
import torch
import torch.nn as nn

class EnergyHead(nn.Module):
    """
    CNN energy head with global receptive field.
    64x64 -> 32 -> 16 -> 8 -> 4, then a position-aware linear readout.
    """
    def __init__(self, image_shape: tuple, width: int = 32):
        super().__init__()
        c, h, w = image_shape
        assert h % 16 == 0 and w % 16 == 0, "H and W must be divisible by 16"

        def down(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=4, stride=2, padding=1),
                nn.SiLU(),
            )

        self.features = nn.Sequential(
            down(c, width),
            down(width, 2 * width),
            down(2 * width, 2 * width),
            down(2 * width, 2 * width),
        )
        self.fc = nn.Linear(2 * width * (h // 16) * (w // 16), 1)

    def forward(self, x: torch.Tensor):
        x = self.features(x)
        return self.fc(torch.flatten(x, 1))
class FactorizedEBM(nn.Module):
    """
    Common interface for energy models composed of multiple heads.
    """

    n_heads: int
    input_shape: tuple

    def _head_outputs(self, x: torch.Tensor, head_idx=None):
        raise NotImplementedError

    def forward(self, x: torch.Tensor, head_idx=None):
        h = self._head_outputs(x, head_idx)
        h = h.reshape(x.shape[0], -1)

        expected = 1 if head_idx is not None else self.n_heads

        if h.shape[1] != expected:
            raise ValueError(
                f"expected {expected} head output(s), got {h.shape[1]}"
            )

        return h.sum(dim=1), h


class EBM(FactorizedEBM):
    """
    Lightweight multi-head Energy-Based Model.
    """

    def __init__(
        self,
        image_shape: tuple,
        n_heads: int = 4,
        batch_size: int = 32
    ) -> None:
        super().__init__()

        self.input_shape = tuple(image_shape)
        self.n_heads = n_heads
        self.batch_size = batch_size

        self.heads = nn.ModuleList([
            EnergyHead(image_shape)
            for _ in range(n_heads)
        ])

    def _head_outputs(self, x: torch.Tensor, head_idx=None):

        if head_idx is not None:
            return self.heads[head_idx](x)

        return torch.cat(
            [head(x) for head in self.heads],
            dim=1
        )

model = EBM(image_shape=img_shape, n_heads=cfg["model"]["n_heads"], batch_size=cfg["data"]["batchsize"])
test_models, head_outputs = model(next(iter(train_loader))[0])

# CREA SAMPLER

sampler = ReplaySampler(model=model,
                        img_shape=img_shape,
                        buffer_size=cfg["generation"]["buffer_size"],
                        noise_fraction=cfg["generation"]["noise_fraction"],
                        device=device)

# TRAINING LOOP

tinfo = train_full_model(model = model, 
                            data_shape = img_shape,
                            n_heads = cfg["model"]["n_heads"],
                            model_folder = model_path,
                            train_loader = train_loader,
                            n_epochs = cfg["training"]["n_epochs"],
                            ebm_learning_rate = cfg["training"]["ebm_lr"],
                            sampler_steps = cfg["training"]["samp_steps"],
                            sampler_step_size = cfg["training"]["step_size"],
                            sampler_buf_sz = cfg["training"]["buffer_size"],
                            sampler_grad_clip= cfg["training"]["grad_clip"],
                            noise_frac = cfg["training"]["noise_fraction"],
                            sampler_noise_std = cfg["training"]["noise_std"],
                            energy_reg = cfg["training"]["energy_reg"],
                            tc_regulariz = None,
                            tc_lr = cfg["training"]["tc_lr"],
                            tc_n_steps = cfg["training"]["tc_steps"],
                            tc_hidden_dim = cfg["training"]["tc_hidden_dim"],
                            device = device,
                            verbose = cfg["training"]["verbose"],
                            progress = cfg["training"]["progress"]
                            )
print("FINISHED TRAINING")
# RISULTATI TRAINIG + SAVE MODEL

plot_traininfo(tinfo, smooth=5, plot_batch= False, save_path=os.path.join(plot_path, "train_info.png"), show=False)
torch.save(model.state_dict(), os.path.join(model_path, "model_final.pth"))

# EVALUATION LOOP
print("EVALUATING MODEL")

samples = sampler.generate(n_samples= cfg["generation"]["n_samples"], 
                           steps=cfg["generation"]["n_steps"]
                           )
show_grid(batch= samples, n = 10, title= "Sampled examples", save_path=plot_path)

# VERIFICA ENERGIE TRAIN VS TEST
# GENERA SAMPLES TOT

compare_real_fake(real=next(iter(train_loader))[0], fake = samples, title="Real vs Fake", save_path = plot_path)

energies = compare_dist_train_test(
    trainloader=train_loader,
    model=model,
    testloader=test_loader,
    title="EBM Energy Distribution",
    save_path=plot_path,
    num_batches=None,
    bins=100,
)


# GENERA DALLE SINGOLE HEADS
for i in range(cfg["model"]["n_heads"]):
    head_i = model.heads[i]
    samples_i, energies = synthetize_image_from_head(head_i, 
                                           n_images=cfg["generation"]["n_samples"], 
                                           steps=cfg["generation"]["n_steps"],
                                           step_size=cfg["generation"]["step_size"],
                                           noise_std=cfg["generation"]["noise_std"],
                                           device=device,
                                           img_shape=img_shape)
    
    show_grid(batch = samples_i, n = 8, title= f"Head_{i}_examples", save_path=plot_path)

print(" By the grace of البوسنة والهرسك, it finished.")