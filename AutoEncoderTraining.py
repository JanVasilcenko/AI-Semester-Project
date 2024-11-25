# %% Parameters
import os
import time
import jax
from matplotlib import pyplot as plt
import numpy as np
import optax
import equinox as eqx
import jax.numpy as jnp
from jax import random

from Utils import one_hot
from EquinoxAE import Autoencoder
from VAE import VariationalAutoencoder

from VisualizeOBJ import visualize_triangle_soup
from preprocessing import load_processed_data, process_folder

from Settings import Settings

BATCH_SIZE = 32
FEATURES = 9
GROUPS = Settings.TRIANGLE_TARGET_COUNT
CYCLE_LENGTH = 100  # Number of epochs per cycle
MAX_BETA = 1.0  # Maximum KL weight


# %% Loss function
def mse_loss(logits, labels):
    # custom error that regulates distance within triangles
    return jnp.mean((labels - logits) ** 2)

def kl_divergence(mu, log_var):
    # KL divergence between N(mu, sigma^2) and N(0, 1)
    return -0.5 * jnp.sum(1 + log_var - jnp.square(mu) - jnp.exp(log_var), axis=-1)

def reparameterize(mu, log_var, key):
    std = jnp.exp(0.5 * log_var)  # Standard deviation
    eps = random.normal(key, std.shape)  # Sample noise
    return mu + eps * std  # Reparameterized sample

def cyclical_annealing(epoch):
    """Cyclical annealing schedule for KL weight.
    
    Args:
        epoch: Current epoch.
    Returns:
        Beta value for KL divergence at the current epoch.
    """
    cycle_position = (epoch % CYCLE_LENGTH) / CYCLE_LENGTH
    return MAX_BETA * max(0, (1 - abs(2 * cycle_position - 1)))

# %% Training step
def loss_fn(model, x, labels):
    """Compute the forward pass and loss."""
    logits = model(x, labels)
    return mse_loss(logits, x)

def vae_loss_fn(model, x, labels, key, kl_weight=1.0):
    """Compute the forward pass and loss for the VAE with adjustable KL weight."""
    encoded_mu, encoded_log_var = model.encoder(x, labels)
    z = reparameterize(encoded_mu, encoded_log_var, key)
    decoded = model.decoder(z, labels)
    recon_loss = mse_loss(decoded, x)  # Reconstruction loss
    kl_loss = jnp.mean(kl_divergence(encoded_mu, encoded_log_var))  # KL divergence loss
    return recon_loss + kl_weight * kl_loss

def train_step(model, x, labels, optimizer, opt_state, key=None, VAE=False, kl_weight=None):
    """Perform a single training step."""

    if VAE:
        loss, grads = eqx.filter_value_and_grad(vae_loss_fn)(model, x, labels, kl_weight=kl_weight, key=key)
    else:
        loss, grads = eqx.filter_value_and_grad(loss_fn)(model, x, labels)

    updates, opt_state = optimizer.update(grads, opt_state)
    model = eqx.apply_updates(model, updates)

    return loss, model, opt_state

# %% Main Training Loop

def train_fn(train_set, validation_set, model, num_epochs, key, VAE=False):
    """Train the autoencoder model and plot training and test loss."""

    train_data, train_labels = train_set 

    # todo move this cast to load_processed_data
    train_data = jnp.array(train_data)
    
    # turn label list into one hots
    train_label_data = jnp.array(train_labels)
    train_label_1h = jax.nn.one_hot(train_label_data, Settings.LABEL_DIM)

    if validation_set is not None:
        validation_data, validation_labels = validation_set
        validation_data = jnp.array(validation_data)
        validation_label_data = jnp.array(validation_labels)
        validation_label_1h = jax.nn.one_hot(validation_label_data, Settings.LABEL_DIM)

    # Initialize optimizer
    optimizer = optax.adam(Settings.LEARNING_RATE)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))

    VAL_INTERVAL = 50
    train_losses = []
    val_losses = []

    # Training loop
    for epoch in range(num_epochs):
        epoch_loss = 0
        kl_weight = cyclical_annealing(epoch)
        for i in range(0, len(train_data), BATCH_SIZE):
            batch = train_data[i : i + BATCH_SIZE]
            batched_labels = train_label_1h[i : i + BATCH_SIZE]
            # Perform a single training step
            if VAE:
                key, subkey = random.split(key)
                batch_loss, model, opt_state = train_step(model, batch, batched_labels, optimizer, opt_state, key=key, VAE=VAE, kl_weight=kl_weight)
            else:
                batch_loss, model, opt_state = train_step(model, batch, batched_labels, optimizer, opt_state)

            epoch_loss += batch_loss

        # Compute average loss for the epoch and record it
        epoch_loss /= (len(train_data) / BATCH_SIZE)
        train_losses.append(epoch_loss)
        print(f"Epoch {epoch + 1}, Loss: {epoch_loss}, KL_Weight: {kl_weight}")

        # Calculate and record test loss every VAL_INTERVAL epochs
        if (validation_set is not None) and (epoch + 1) % VAL_INTERVAL == 0:
            if VAE:
                test_loss = vae_loss_fn(model, validation_data, validation_label_1h, key=key, kl_weight=kl_weight)
            else:
                test_loss = loss_fn(model, validation_data, validation_label_1h)

            val_losses.append(test_loss)
            print(f"Validation Loss at Epoch {epoch + 1}: {test_loss}")

    # Plot training and test loss
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, num_epochs + 1), train_losses, label="Training Loss")

    if(validation_set is not None):
        plt.plot(range(1, num_epochs + 1, VAL_INTERVAL), val_losses, label="Test Loss", marker='o')
        
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Training and Validation Loss")
    plt.show()

    return model

# for now label can only be a string, later when we train on all labels, this will be extended to also support lists
def train_auto_encoder(num_epochs : int, train_set, validation_set, VAE=False):

    key = random.PRNGKey(0)

    if (VAE):
        model = VariationalAutoencoder(
            label_dim=Settings.LABEL_DIM,
            key=key
        )
    else:
        # Initialize the autoencoder
        model = Autoencoder(
            label_dim=Settings.LABEL_DIM,
            key=key)

    print()
    print("-------------------------------------------")
    print("-------------STARTING TRAINING-------------")
    print("-------------------------------------------")
    print()

    # Run training
    model = train_fn(
        train_set=train_set,
        validation_set=validation_set, 
        model=model,
        num_epochs=num_epochs, 
        key=key,
        VAE=VAE)
    
    return model

# for now label can only be a string, later when we train on all labels, this will be extended to also support lists
def visualize_reconstructions(model, data, VAE=False):

    v_data, labels = data
    v_data = jnp.array(v_data)
    labels = one_hot(labels)
    if VAE:
        logits, _, _ = model(v_data, labels)
    else:
        logits = model(v_data, labels)

    for i in range(v_data.shape[0]):
        visualize_triangle_soup(np.array(logits[i]), "reconst-" + str(i), multiple_angles=True)
        visualize_triangle_soup(np.array(v_data[i]), "org-"  + str(i), multiple_angles=True)
        time.sleep(0.5)


# %%
