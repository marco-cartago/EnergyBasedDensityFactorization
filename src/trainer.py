import pickle
from time import time_ns

import torch
import torch.nn as nn
import tqdm

from src.sampler import ReplaySampler
from src.information import TCEstimator
from src.train import train_one_epoch
import torch.optim as O


def train_full_model(
    model: nn.Module,
    data_shape: tuple,
    n_heads: int,
    model_folder: str,
    train_loader,
    n_epochs=5,
    ebm_learning_rate=1e-3,

    sampler_steps=20,
    sampler_step_size=0.1,
    sampler_buf_sz=128,
    sampler_grad_clip=0.3,
    sampler_noise_std=0.005,

    noise_frac=0.05,

    energy_reg=1e-1,
    tc_regulariz=None,

    tc_lr=1e-4,
    tc_hidden_dim=8,
    tc_n_steps=5,

    device: torch.device = torch.device("cpu"),
    verbose=False,
    progress = False
):

    model.to(device)

    optimizer = O.Adam(model.parameters(), lr=ebm_learning_rate, betas=(0.0, 0.999))

    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, total_iters=5
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs, eta_min=1e-6
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[5]
    )


    sampler = ReplaySampler(
        model,
        img_shape=data_shape,
        buffer_size=sampler_buf_sz,
        noise_fraction=noise_frac,
        device=device,
    )

    total_correlation_estimator = None

    if tc_regulariz is not None:
        total_correlation_estimator = TCEstimator(
            d=n_heads,
            hidden_dim=tc_hidden_dim,
            lr=tc_lr,
            device=device,
        )
        total_correlation_estimator.to(device)

    traininfos = []


    loopwrapper = (lambda x: x) if not progress else (lambda x: tqdm.tqdm(x))

    for epoch in loopwrapper(range(1, n_epochs+1)):
        epoch_loss, traininfo = train_one_epoch(
            model,
            sampler,
            train_loader,
            optimizer,
            sampler_steps=sampler_steps,
            sampler_step_size=sampler_step_size,
            sampler_noise_std=sampler_noise_std,
            sampler_grad_clip=sampler_grad_clip,
            energy_reg=energy_reg,
            tc_regularizations=tc_regulariz,
            head_reg=total_correlation_estimator,
            tc_n_steps=tc_n_steps,
            device=device,
            progress=progress
        )

        if scheduler is not None:
            scheduler.step()

        if verbose:
            print(f"Epoch {epoch}, Loss: {epoch_loss:.4f}")

        traininfos.append(traininfo)

        if epoch == n_epochs:
            model_file = (
                f"{model_folder}/"
                + f"{model.__class__.__name__}_{epoch}_epochs_{data_shape}"
                + f"_shape_{model.n_heads}_heads_{time_ns()}"
            )
            traininf_f = model_file + ".tinfo"
            modelf = model_file + ".pth"

            with open(traininf_f, "b+w") as f:
                pickle.dump(traininfos, f)

            with open(modelf, "b+w") as f:
                torch.save(model.state_dict(), f)

    return traininfos
