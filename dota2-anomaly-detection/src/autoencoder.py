"""PyTorch autoencoder and post-training reconstruction scores."""
import numpy as np
import pandas as pd
import torch
from torch import nn

from src.models import Detection
from src.preprocessing import SEED, FEATURES, FEATURES_V2, engineer_features, scale_features, negative_transform


class Autoencoder(nn.Module):
    """Symmetric fully connected network with a three-dimensional bottleneck."""
    def __init__(self, input_dim, hidden_dim=6, latent_dim=3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def as_tensor(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def fit_autoencoder(x, optimizer_name="adam", epochs=2000):
    """Full-batch training, CPU and fixed seed for a reproducible baseline."""
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    tensor = as_tensor(x)
    model = Autoencoder(tensor.shape[1])
    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    elif optimizer_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
    criterion = nn.MSELoss()
    history = []
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        reconstructed = model(tensor)
        loss = criterion(reconstructed, tensor)
        loss.backward()
        optimizer.step()
        history.append(loss.item())
    model.eval()
    return model, history


@torch.no_grad()
def reconstruct(model, x):
    model.eval()
    return model(as_tensor(x)).numpy()


def reconstruction_scores(x, reconstructed, asymmetric=False):
    residual = np.asarray(x, dtype=np.float32) - reconstructed
    if asymmetric:
        residual = np.maximum(0, residual)
    return (residual ** 2).mean(axis=1)


def score_autoencoder(model, train_x, test_x, asymmetric=False):
    train_scores = reconstruction_scores(train_x, reconstruct(model, train_x), asymmetric)
    test_scores = reconstruction_scores(test_x, reconstruct(model, test_x), asymmetric)
    return Detection.from_quantile(train_scores, test_scores)


def autoencoder_experiments(train, test, epochs=2000):
    train_scaled, test_scaled, _ = scale_features(train, test, FEATURES)
    train_negative, test_negative = negative_transform(train_scaled), negative_transform(test_scaled)
    train_v2, test_v2 = engineer_features(train), engineer_features(test)
    x_train_v2, x_test_v2, _ = scale_features(train_v2, test_v2, FEATURES_V2)
    high_is_bad = ("deaths_per_min", "relative_deaths")
    neg_train_v2 = negative_transform(x_train_v2, high_is_bad)
    neg_test_v2 = negative_transform(x_test_v2, high_is_bad)
    models, histories, detections = {}, {}, {}
    for name, x_train, x_test in [
        ("Autoencoder", train_scaled, test_scaled),
        ("Negative AE V1", train_negative, test_negative),
        ("Negative AE V2", neg_train_v2, neg_test_v2),
    ]:
        model, history = fit_autoencoder(x_train, epochs=epochs)
        models[name], histories[name] = model, history
        detections[name] = score_autoencoder(model, x_train, x_test)
    detections["Asymmetric AE"] = score_autoencoder(
        models["Negative AE V2"], neg_train_v2, neg_test_v2, asymmetric=True)
    sgd_model, sgd_history = fit_autoencoder(train_scaled, optimizer_name="sgd", epochs=epochs)
    histories["SGD baseline"] = sgd_history
    return detections, histories, models, (neg_train_v2, neg_test_v2)
