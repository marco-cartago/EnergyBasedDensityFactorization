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

from icecream import ic

# IMPORT FUNZIONI
from src.data_import import load_lfw, load_fashion_mnist
from src.plot import show_grid, plot_traininfo, compare_real_fake, compare_dist_train_test
from src.sampler import ReplaySampler
from src.trainer import train_full_model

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

ic(next(iter(train_loader)))
img_shape = (1, 28, 28)
show_grid(batch= next(iter(train_loader))[0], n = 10, title= "Data examples", save_path=plot_path)

print(f"[INFO] Data loaded. Train samples: {len(train_loader.dataset)}, Test samples: {len(test_loader.dataset)}")
print(f"[INFO] image size: {cfg['data']['image_size']}, batch size: {cfg['data']['batchsize']}, test size: {cfg['data']['test_size']}, max samples: {cfg['data']['max_samples']}")

# DEFINIZIONE MODELLO
import torch
import torch.nn as nn


class EnergyHead(nn.Module):
    """
    Lightweight CNN energy head.
    """
    def __init__(self, image_shape: tuple):
        super().__init__()

        c, h, w = image_shape

        self.features = nn.Sequential(
            nn.Conv2d(c, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AvgPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AvgPool2d(2),

            nn.AdaptiveAvgPool2d(1),
        )

        self.fc = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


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
                        buffer_size=cfg["sampling"]["buffer_size"],
                        noise_fraction=cfg["sampling"]["noise_fraction"],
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
show_grid(batch= samples, n = 10, title= "Data examples", save_path=plot_path)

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


def sample_from_head(
    model,
    head_idx,
    n_samples=8,
    img_shape=None,
    device=None,
    steps=60,
    step_size=10.0,
    noise_std=0.005,
    grad_clip=0.03,
):
    """
    Generate samples using Langevin dynamics on a single EnergyHead.

    Args:
        model: EnergyModel containing multiple heads.
        head_idx: Index of the head to sample from.
        n_samples: Number of samples to generate.
        img_shape: Image shape (C, H, W). If None, inferred from model.
        device: Sampling device.
        steps: Number of Langevin steps.
        step_size: Langevin step size.
        noise_std: Standard deviation of Langevin noise.
        grad_clip: Gradient clipping value.

    Returns:
        Tensor [n_samples, C, H, W] containing generated samples.
    """

    if device is None:
        device = next(model.parameters()).device

    if img_shape is None:
        img_shape = model.heads[head_idx].input_shape

    head = model.heads[head_idx]

    was_training = model.training
    flags = [p.requires_grad for p in head.parameters()]

    model.eval()

    for p in head.parameters():
        p.requires_grad_(False)

    # Initialize samples from uniform noise [-1, 1]
    x = torch.rand(n_samples, *img_shape, device=device) * 2 - 1

    try:
        for _ in range(steps):

            noise = noise_std * torch.randn_like(x)

            x.requires_grad_(True)

            with torch.enable_grad():

                energy = head(x)

                grad = torch.autograd.grad(
                    energy.float().sum(),
                    x
                )[0]

            grad = grad.clamp(-grad_clip, grad_clip)

            x = (
                x.detach()
                - step_size * grad
                + noise
            ).clamp(-1.0, 1.0)

    finally:
        for p, flag in zip(head.parameters(), flags):
            p.requires_grad_(flag)

        model.train(was_training)

    return x.detach()

def sample_and_plot_heads(
    model,
    n_samples=8,
    steps=60,
    step_size=10.0,
    noise_std=0.005,
    grad_clip=0.03,
    device=None,
    title="Samples from individual heads",
    save_path=None,
):
    """
    Generate and visualize samples from each individual EnergyHead.

    Each row corresponds to one head.
    Each column corresponds to one generated sample.

    Returns:
        Dictionary containing samples from each head.
    """

    n_heads = model.n_heads

    if device is None:
        device = next(model.parameters()).device

    img_shape = model.heads[0].input_shape

    samples_per_head = {}

    fig, axes = plt.subplots(
        n_heads,
        n_samples,
        figsize=(2 * n_samples, 2 * n_heads),
        squeeze=False,
    )

    for head_idx in range(n_heads):

        # Generate samples using only the selected head
        samples = sample_from_head(
            model=model,
            head_idx=head_idx,
            n_samples=n_samples,
            img_shape=img_shape,
            device=device,
            steps=steps,
            step_size=step_size,
            noise_std=noise_std,
            grad_clip=grad_clip,
        )

        samples_per_head[head_idx] = samples.cpu()

        # Plot generated samples
        for j in range(n_samples):

            img = samples[j].detach().cpu()

            # CHW -> HWC
            if img.shape[0] == 1:
                img = img.squeeze(0)
            else:
                img = img.permute(1, 2, 0)

            axes[head_idx, j].imshow(
                img,
                cmap="gray" if len(img_shape) == 1 or img_shape[0] == 1 else None,
                vmin=-1,
                vmax=1,
            )

            axes[head_idx, j].axis("off")

            if head_idx == 0:
                axes[head_idx, j].set_title(f"Sample {j+1}")

        # Label each row with its corresponding head
        axes[head_idx, 0].set_ylabel(
            f"Head {head_idx}",
            fontsize=12,
            rotation=90,
            labelpad=15,
        )

    fig.suptitle(title, fontsize=14)

    plt.tight_layout()

    if save_path is not None:
        os.makedirs(save_path, exist_ok=True)

        plt.savefig(
            os.path.join(save_path, f"{title}.png"),
            bbox_inches="tight",
            dpi=300,
        )

    plt.show()
    plt.close(fig)

    return samples_per_head

samples = sample_and_plot_heads(
    model=model,
    n_samples=8,
    steps=60,
    step_size=10.0,
    noise_std=0.005,
    grad_clip=0.03,
    title="Individual Heads Sampling",
    save_path=plot_path,
)

