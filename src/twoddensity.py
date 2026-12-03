import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Ellipse


# Dataset
# ----------------------------------------------------------------------------
def _sample_truncated(rng, mean, cov, n):
    """n samples from N(mean, cov), truncated to [-1,1]^2 by rejection."""
    out = np.empty((0, 2))
    while len(out) < n:
        pts = rng.multivariate_normal(mean, cov, size=2 * n + 16)
        pts = pts[((pts >= -1) & (pts <= 1)).all(axis=1)]
        out = np.concatenate([out, pts])
    return out[:n]


def _random_covs(rng, n, std_range):
    """n random SPD 2x2 matrices: Sigma = R diag(s1^2, s2^2) R^T."""
    theta = rng.uniform(0, np.pi, size=n)
    s = rng.uniform(*std_range, size=(n, 2))  # axis std devs
    c, si = np.cos(theta), np.sin(theta)
    R = np.stack([np.stack([c, -si], -1), np.stack([si, c], -1)], -2)  # (n, 2, 2)
    return R @ (s[:, :, None] ** 2 * np.eye(2)) @ R.transpose(0, 2, 1)


def mog_dataset(
    n_samples=1000,
    n_classes=3,
    comps_per_class=1,
    std_range=(0.03, 0.08),
    covs=None,
    seed=None,
):
    """
    Randomly generates a classification problem from a mixture of gaussians
    with full (non-isotropic) covariances.

    Each class owns `comps_per_class` gaussian components. Covariances are
    Sigma = R(theta) diag(s1^2, s2^2) R(theta)^T with theta ~ U(0, pi) and
    s1, s2 ~ U(std_range), unless `covs` of shape (n_comps, 2, 2) is given.
    Centers are drawn uniformly in [0,1]^2 with a margin of 2 * the largest
    axis std of the component. Samples are truncated to [0,1]^2 by rejection.

    Returns
    -------
    x       : (N, 2) float tensor in [0,1]^2
    y       : (N,)   long tensor, class labels in {0, ..., n_classes-1}
    centers : (n_comps, 2)    float tensor
    covs    : (n_comps, 2, 2) float tensor (covariances before truncation)
    """
    rng = np.random.default_rng(seed)
    n_comps = n_classes * comps_per_class

    if covs is None:
        covs = _random_covs(rng, n_comps, std_range)
    else:
        covs = np.asarray(covs, dtype=float)
        assert covs.shape == (n_comps, 2, 2)

    max_std = np.sqrt(np.linalg.eigvalsh(covs)[:, -1])
    m = np.minimum(2 * max_std, 1.0)[:, None]

    centers = rng.uniform(-1 + m, 1 - m, size=(n_comps, 2))

    comp = rng.integers(0, n_comps, size=n_samples)  # uniform weights
    x = np.empty((n_samples, 2))
    for k in range(n_comps):
        idx = np.where(comp == k)[0]
        if len(idx):
            x[idx] = _sample_truncated(rng, centers[k], covs[k], len(idx))

    y = comp // comps_per_class  # component -> class
    return (
        torch.from_numpy(x).float(),
        torch.from_numpy(y).long(),
        torch.from_numpy(centers).float(),
        torch.from_numpy(covs).float(),
    )


def mog_circle_dataset(
    n_samples=1000,
    n_classes=3,
    comps_per_class=1,
    std_range=(0.03, 0.08),
    covs=None,
    seed=None,
):
    """
    Randomly generates a classification problem from a mixture of gaussians
    with full (non-isotropic) covariances.

    Each class owns `comps_per_class` gaussian components. Covariances are
    Sigma = R(theta) diag(s1^2, s2^2) R(theta)^T with theta ~ U(0, pi) and
    s1, s2 ~ U(std_range), unless `covs` of shape (n_comps, 2, 2) is given.
    Centers are drawn uniformly in [0,1]^2 with a margin of 2 * the largest
    axis std of the component. Samples are truncated to [0,1]^2 by rejection.

    Returns
    -------
    x       : (N, 2) float tensor in [0,1]^2
    y       : (N,)   long tensor, class labels in {0, ..., n_classes-1}
    centers : (n_comps, 2)    float tensor
    covs    : (n_comps, 2, 2) float tensor (covariances before truncation)
    """
    rng = np.random.default_rng(seed)
    n_comps = n_classes * comps_per_class

    if covs is None:
        covs = _random_covs(rng, n_comps, std_range)
    else:
        covs = np.asarray(covs, dtype=float)
        assert covs.shape == (n_comps, 2, 2)

    max_std = np.sqrt(np.linalg.eigvalsh(covs)[:, -1])  # (n_comps,)
    m = np.minimum(2 * max_std, 0.5)[:, None]
    theta = np.linspace(0, 2 * np.pi, n_comps, endpoint=False)

    radius = 0.7
    center_x, center_y = 0.0, 0.0

    centers = np.stack(
        [center_x + radius * np.cos(theta), center_y + radius * np.sin(theta)], axis=1
    )

    centers = np.clip(centers, -1 + m, 1 - m)

    comp = rng.integers(0, n_comps, size=n_samples)  # uniform weights
    x = np.empty((n_samples, 2))
    for k in range(n_comps):
        idx = np.where(comp == k)[0]
        if len(idx):
            x[idx] = _sample_truncated(rng, centers[k], covs[k], len(idx))

    y = comp // comps_per_class  # component -> class
    return (
        torch.from_numpy(x).float(),
        torch.from_numpy(y).long(),
        torch.from_numpy(centers).float(),
        torch.from_numpy(covs).float(),
    )


# Model evaluation on a grid
# ----------------------------------------------------------------------------
@torch.no_grad()
def _eval_on_grid(
    model,
    res=200,
    mode="log_density",
    device=None,
    chunk=8192,
    include_full=True,
    full_fn=None,
):
    """
    Evaluates every head of `model` (and, if include_full, the full model)
    on a res x res grid over [0,1]^2.

    Returns X, Y of shape (res, res) and Z of shape (n_panels, res, res),
    where the panels are [head_0, ..., head_{H-1}, full model].
    """
    if device is None:
        try:
            device = next(model.parameters()).device
        except (StopIteration, AttributeError):
            device = torch.device("cpu")

    lin = np.linspace(-1, 1, res)
    X, Y = np.meshgrid(lin, lin, indexing="xy")  # X varies along columns
    grid = torch.from_numpy(np.stack([X, Y], -1).reshape(-1, 1, 2)).float().to(device)

    def head_fn(i):
        return lambda x: model(x, head_idx=i)[0]

    fns = [head_fn(i) for i in range(model.n_heads)]
    if include_full:
        fns.append(full_fn if full_fn is not None else lambda x: model(x)[0])

    def run(fn):
        outs = []
        for i in range(0, len(grid), chunk):
            batch = grid[i : i + chunk]
            o = fn(batch).reshape(-1)
            if o.numel() != len(batch):
                raise ValueError(
                    f"expected one scalar per point, got {o.numel()} values for "
                    f"{len(batch)} points; pass `full_fn` to reduce it to a scalar"
                )
            outs.append(o)
        return torch.cat(outs).cpu().numpy().reshape(res, res)

    was_training = model.training
    model.eval()
    try:
        Z = np.stack([run(fn) for fn in fns])
    finally:
        model.train(was_training)

    # Outputs are generally unnormalized: shift per panel before exponentiating
    if mode == "log_density":
        Z = np.exp(Z - Z.max(axis=(1, 2), keepdims=True))
    elif mode == "energy":
        Z = np.exp(-(Z - Z.min(axis=(1, 2), keepdims=True)))
    elif mode != "raw":
        raise ValueError(f"unknown mode: {mode!r}")

    return X, Y, Z


def _n_panels(model, include_full):
    return model.n_heads + int(include_full)


# Plotting
# ----------------------------------------------------------------------------
def plot_model_density(
    model,
    axes=None,
    res=200,
    mode="log_density",
    device=None,
    cmap="magma",
    levels=30,
    include_full=True,
    full_fn=None,
    save_path=None,
    shared_scale=True,
):
    X, Y, Z = _eval_on_grid(
        model,
        res,
        mode,
        device,
        include_full=include_full,
        full_fn=full_fn,
    )

    n = len(Z)

    if axes is None:
        fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), squeeze=False)
        axes = axes.ravel()
    else:
        # Accept either a single Axes or an array/list of Axes.
        axes = np.asarray(axes, dtype=object).ravel()
        fig = axes[0].figure

    if len(axes) < n:
        raise ValueError(f"Expected at least {n} axes, but got {len(axes)}.")

    titles = [f"head {k}" for k in range(model.n_heads)]
    if include_full:
        titles.append("full model")

    if shared_scale:
        vmin = min(np.nanmin(z) for z in Z)
        vmax = max(np.nanmax(z) for z in Z)
        shared_levels = np.linspace(vmin, vmax, levels)

    contour_sets = []

    for ax, z, title in zip(axes, Z, titles):
        if shared_scale:
            panel_levels = shared_levels
        else:
            panel_levels = np.linspace(
                np.nanmin(z),
                np.nanmax(z),
                levels,
            )

        contour = ax.contourf(X, Y, z, levels=panel_levels, cmap=cmap)
        contour_sets.append(contour)

        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_aspect("equal")
        ax.set_title(title)

    # One colorbar for all panels, using their common color scale.
    if shared_scale:
        fig.colorbar(
            contour_sets[0],
            ax=axes[:n].tolist(),
            label=mode,
            shrink=0.9,
        )

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=300)

    return axes


def draw_cov_ellipses(ax, centers, covs, comps_per_class=1, n_std=2.0, lw=1.2):
    """Draws the n_std-sigma contour of each (untruncated) component, colored by class."""
    centers = np.asarray(centers)
    covs = np.asarray(covs)
    cmap = plt.get_cmap("tab10")
    for k, (mu, S) in enumerate(zip(centers, covs)):
        w, V = np.linalg.eigh(S)  # ascending eigenvalues
        angle = np.degrees(np.arctan2(V[1, 1], V[0, 1]))  # direction of largest axis
        width, height = 2 * n_std * np.sqrt(w[::-1])
        ax.add_patch(
            Ellipse(
                mu,
                width,
                height,
                angle=angle,
                fill=False,
                edgecolor=cmap((k // comps_per_class) % 10),
                linewidth=lw,
                linestyle="--",
            )
        )


def plot_gm_points(
    x,
    y,
    model=None,
    axes=None,
    point_size=8,
    alpha=0.8,
    centers=None,
    covs=None,
    comps_per_class=1,
    include_full=True,
    mode="raw",
    full_fn=None,
    save_path=None,
    title=None,
    **density_kwargs,
):
    """
    Plots points generated from a MOG on the 2d plane, colored by class.
    If a model is provided, its densities are drawn underneath: one panel per
    head plus one for the full model (include_full). If centers and covs are
    given, the 2-sigma ellipses of the true components are overlaid.
    Extra kwargs go to plot_model_density.
    """

    x = x.detach().cpu().numpy()
    y = y.detach().cpu().numpy()

    n_panels = _n_panels(model, include_full) if model is not None else 1
    if axes is None:
        fig, axes = plt.subplots(1, n_panels, figsize=(4 * n_panels, 4), squeeze=False)
        axes = axes.ravel()

    if model is not None:
        plot_model_density(
            model,
            axes=axes,
            mode=mode,
            include_full=include_full,
            full_fn=full_fn,
            **density_kwargs,
        )

    cmap = plt.get_cmap("tab10")
    for ax in axes:
        for c in np.unique(y):
            m = y == c
            ax.scatter(
                x[m, 0],
                x[m, 1],
                s=point_size,
                alpha=alpha,
                color=cmap(int(c) % 10),
                edgecolors="white",
                linewidths=0.3,
                label=f"class {c}",
            )
        if covs is not None:
            draw_cov_ellipses(ax, centers, covs, comps_per_class)
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_aspect("equal")
    axes[0].legend(loc="upper right", fontsize=7)
    if title is not None:
        axes[0].set_title(title)
    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight", dpi=300)
    return axes
