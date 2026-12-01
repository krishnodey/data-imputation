import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

RANDOM_SEED = 42

class Generator(nn.Module):
    #Generate raw estimates for every cell, observed and missing.
    def __init__(self, data_dim, hidden_dim):
        #Initialize the generator network.
        super(Generator, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(data_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, data_dim),
            nn.Sigmoid()
        )

    def forward(self, x_bar, m, z):
        #Noise is supplied only at missing positions.
        inputs = torch.cat([x_bar, m, (1 - m) * z], dim=1)
        #Return the raw output so the reconstruction loss can see observed cells.
        #Callers combine it with the observed values.
        return self.net(inputs)


class Discriminator(nn.Module):
    #Predict the observation mask from completed samples and hint data.
    def __init__(self, data_dim, hidden_dim):
        """Initialize the discriminator network."""
        super(Discriminator, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(data_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, data_dim),
            nn.Sigmoid()
        )

    def forward(self, x_tilde, h):
        #Estimate observation probabilities for each data value.
        inputs = torch.cat([x_tilde, h], dim=1)
        return self.net(inputs)


def sample_z(batch_size, data_dim):
    #Sample uniform noise for GAIN inputs.
    return torch.rand(batch_size, data_dim)


def sample_hint_matrix(m, p_hint):
    #Create a hint matrix by partially revealing the observation mask.
    batch_size, data_dim = m.shape
    u = torch.rand(batch_size, data_dim)
    hint_mask = (u < p_hint).float()
    # Unrevealed entries are set to 0.5 so the discriminator must infer them; the rest reveal the mask.
    return hint_mask * m + 0.5 * (1 - hint_mask)


def set_random_seed():
    """Set random seeds for reproducible GAIN training."""
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(RANDOM_SEED)
        torch.cuda.manual_seed_all(RANDOM_SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _train_step(generator, discriminator, g_optimizer, d_optimizer, batch_x, batch_m, alpha, p_hint):
    #Run one discriminator update and one generator update on a minibatch.
    bs, data_dim = batch_x.shape

    # Train Discriminator
    z = sample_z(bs, data_dim)
    h = sample_hint_matrix(batch_m, p_hint)

    # The generator is fixed during the discriminator step.
    with torch.no_grad():
        x_hat = generator(batch_x, batch_m, z)
        x_tilde = batch_m * batch_x + (1 - batch_m) * x_hat

    d_prob = discriminator(x_tilde, h)
    # Discriminator loss predicts the observation mask from completed samples.
    d_loss = -torch.mean(
        batch_m * torch.log(d_prob + 1e-8) +
        (1 - batch_m) * torch.log(1 - d_prob + 1e-8)
    )

    d_optimizer.zero_grad()
    d_loss.backward()
    d_optimizer.step()

    # Train Generator
    z = sample_z(bs, data_dim)
    h = sample_hint_matrix(batch_m, p_hint)

    x_hat = generator(batch_x, batch_m, z)
    x_tilde = batch_m * batch_x + (1 - batch_m) * x_hat

    d_prob = discriminator(x_tilde, h)
    g_loss_adversarial = -torch.mean((1 - batch_m) * torch.log(d_prob + 1e-8))
    # Reconstruction trains the raw generator output to match observed cells.
    # The clamp avoids 0/0 when a batch has no observed values.
    g_loss_mse = torch.sum(batch_m * (batch_x - x_hat) ** 2) / torch.sum(batch_m).clamp(min=1.0)
    g_loss = g_loss_adversarial + alpha * g_loss_mse

    g_optimizer.zero_grad()
    g_loss.backward()
    g_optimizer.step()
    return d_loss, g_loss


def train_gain(data, mask, epochs=1000, batch_size=64, alpha=100, p_hint=0.9, lr=0.001,
               iterations=None, hidden_mult=2, verbose=True):
    #Train GAIN generator and discriminator models.
    #With iterations=None, training runs full epochs over the data (cost grows with rows).
    #With iterations set, training runs that many random minibatch updates (cost independent of rows).
    set_random_seed()
    data_tensor = torch.tensor(data, dtype=torch.float32)
    mask_tensor = torch.tensor(mask, dtype=torch.float32)

    data_dim = data.shape[1]
    hidden_dim = max(1, int(round(data_dim * hidden_mult)))

    generator = Generator(data_dim, hidden_dim)
    discriminator = Discriminator(data_dim, hidden_dim)

    g_optimizer = optim.Adam(generator.parameters(), lr=lr)
    d_optimizer = optim.Adam(discriminator.parameters(), lr=lr)

    if verbose:
        print("Starting GAIN Training...")

    if iterations is not None:
        n_rows = data_tensor.shape[0]
        bs = min(batch_size, n_rows)
        for iteration in range(int(iterations)):
            idx = torch.randint(0, n_rows, (bs,))
            d_loss, g_loss = _train_step(
                generator, discriminator, g_optimizer, d_optimizer,
                data_tensor[idx], mask_tensor[idx], alpha, p_hint,
            )
            if verbose and ((iteration + 1) % 1000 == 0 or iteration == 0):
                print(f"Iteration [{iteration+1}/{iterations}], D Loss: {d_loss.item():.4f}, G Loss: {g_loss.item():.4f}")
        return generator

    dataset = TensorDataset(data_tensor, mask_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    for epoch in range(epochs):
        for batch_x, batch_m in dataloader:
            d_loss, g_loss = _train_step(
                generator, discriminator, g_optimizer, d_optimizer,
                batch_x, batch_m, alpha, p_hint,
            )
        if verbose and ((epoch + 1) % 100 == 0 or epoch == 0):
            print(f"Epoch [{epoch+1}/{epochs}], D Loss: {d_loss.item():.4f}, G Loss: {g_loss.item():.4f}")

    return generator
