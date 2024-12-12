# %% Parameters
import os
import time
import jax
from matplotlib import pyplot as plt
import numpy as np
import optax
import equinox as eqx
import jax.numpy as jnp
from jax import jit, random

from EquinoxAE import Autoencoder
from VAE import VariationalAutoencoder
from VanillaAE import VanillaAutoencoder
from VanillaWAE import VanillaWassersteinAutoencoder as VWAE
from VisualizeOBJ import visualize_triangle_soup
from preprocessing import load_processed_data, process_folder
from LossUtils import mse_loss, mmd_loss, latent_l2_penalty
from Augmentation import get_augmented_data
from Utils import one_hot
from Settings import Settings
from optax import cosine_decay_schedule

BATCH_SIZE = Settings.BATCH_SIZE
FEATURES = 9
NUMBER_BINS = 256
alpha = 0.3
beta = 0.3
GROUPS = Settings.TRIANGLE_TARGET_COUNT
CYCLE_LENGTH = 75  # Number of epochs per cycle
MAX_BETA = Settings.MAX_BETA  # Maximum KL weight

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

    # block kl completely for the first X
    # blocking_epochs = Settings.EPOCH_NUMBER/2
    # if epoch < blocking_epochs:
    #     return 0
    blocking_epochs = 0

    cycle_position = ((epoch - blocking_epochs) % CYCLE_LENGTH) / CYCLE_LENGTH
    return MAX_BETA * max(0, (1 - abs(2 * cycle_position - 1)))

# %% Training step
def loss_fn(model, x, labels):
    """Compute the forward pass and loss."""
    logits = model(x, labels)
    return mse_loss(logits, x)# + alpha * edge_distance_loss(x, logits) + beta * smoothness_loss(x, logits)

def vae_loss_fn(model, x, labels, key, kl_weight=1.0, lambda_reg=10.0, sigma=1.0):
    """Compute the forward pass and loss for the VAE with Wasserstein regularization."""
    # Forward pass
    encoded_mu, encoded_log_var = model.encoder(x, labels)
    z = reparameterize(encoded_mu, encoded_log_var, key)
    decoded = model.decoder(z, labels)
    
    # Reconstruction loss
    recon_loss = mse_loss(decoded, x)
    #recon_loss = chamfer_distance(decoded, x)  
    
    # check if z has three dimensions
    if len(z.shape) == 2:
        z = jnp.expand_dims(z, axis=1)

    # Wasserstein loss via MMD
    prior_samples = random.normal(key, z.shape)  # Prior samples (e.g., Gaussian)
    wasserstein_reg = mmd_loss(z, prior_samples, sigma=sigma)  # Compute MMD regularization
    l2_penalty = latent_l2_penalty(z)

    total_loss = recon_loss + kl_weight * wasserstein_reg + Settings.L2_PENALTY_WEIGHT * l2_penalty

    return total_loss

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

    if VAE:
        vanilla_model = VWAE(
            key=key,
            label_dim=Settings.LABEL_DIM
            )
    else:
        vanilla_model = VanillaAutoencoder(
            key=key,
            label_dim=Settings.LABEL_DIM
        )

    train_data, train_labels = train_set 

    # todo move this cast to load_processed_data
    train_data = jnp.array(train_data)
    # get train data  + augmented data
    train_data, train_labels = get_augmented_data(train_data, train_labels)

    train_label_data = jnp.array(train_labels)
    train_label_1h = jax.nn.one_hot(train_label_data, Settings.LABEL_DIM)

    if validation_set is not None:
        validation_data, validation_labels = validation_set
        validation_data = jnp.array(validation_data)
        validation_label_data = jnp.array(validation_labels)
        validation_label_1h = jax.nn.one_hot(validation_label_data, Settings.LABEL_DIM)

    # Initialize optimizer
    lr_schedule = cosine_decay_schedule(init_value=Settings.END_LEARNING_RATE, decay_steps=Settings.EPOCH_NUMBER, alpha=Settings.START_LEARNING_RATE)
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),  # Clip gradients above a certain norm
        optax.adam(lr_schedule)
    )
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))

    vanilla_optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),  # Clip gradients above a certain norm
        optax.adam(lr_schedule)
    )
    vanilla_opt_state = optimizer.init(eqx.filter(vanilla_model, eqx.is_inexact_array))

    VAL_INTERVAL = 50

    train_losses = []
    vanilla_train_losses = []

    val_losses = []
    vanilla_val_losses = []

    # Training loop
    for epoch in range(num_epochs):
        epoch_loss = 0
        vanilla_epoch_loss = 0

        kl_weight = cyclical_annealing(epoch)

        perm = jax.random.permutation(key, len(train_data))
        train_data = train_data[perm]
        train_label_1h = train_label_1h[perm]

        epoch_counter = 0

        # Shuffle order of data
        key, subkey = random.split(key)
        perm = jax.random.permutation(subkey, len(train_data))
        train_data = train_data[perm]
        train_label_1h = train_label_1h[perm]

        for i in range(0, len(train_data), BATCH_SIZE):
            epoch_counter += 1
            batch = train_data[i : i + BATCH_SIZE]
            batched_labels = train_label_1h[i : i + BATCH_SIZE]

            key, subkey = random.split(key)
            subkeys = random.split(subkey, batch.shape[0])  # One subkey for each point

            labels = train_label_1h[i : i + BATCH_SIZE]
            
            # Perform a single training step
            if VAE:
                key, subkey = random.split(key)
                batch_loss, model, opt_state = train_step(model, batch, labels, optimizer, opt_state, key=subkey, VAE=VAE, kl_weight=kl_weight)
                v_batch_loss, vanilla_model, vanilla_opt_state = train_step(vanilla_model, batch, labels, vanilla_optimizer, vanilla_opt_state, key=subkey, VAE=VAE, kl_weight=kl_weight)
           
            else:
                batch_loss, model, opt_state = train_step(model, batch, labels, optimizer, opt_state)
                # v for vanilla
                v_batch_loss, vanilla_model, vanilla_opt_state = train_step(vanilla_model, batch, labels, vanilla_optimizer, vanilla_opt_state)

            epoch_loss += batch_loss
            vanilla_epoch_loss += v_batch_loss

        # Compute average loss for the epoch and record it
        epoch_loss /= epoch_counter
        vanilla_epoch_loss /= epoch_counter
        train_losses.append(epoch_loss)
        vanilla_train_losses.append(vanilla_epoch_loss)

        if epoch % 10 == 0:
            print(f"Epoch {epoch + 1}, Loss: {epoch_loss}, KL_Weight: {kl_weight}, Vanilla Loss: {vanilla_epoch_loss}")

        # Calculate and record test loss every VAL_INTERVAL epochs
        if (validation_set is not None) and (epoch + 1) % VAL_INTERVAL == 0:
            if VAE:
                test_loss = vae_loss_fn(model, validation_data, validation_label_1h, key=key, kl_weight=kl_weight)
                vanilla_test_loss = vae_loss_fn(vanilla_model, validation_data, validation_label_1h, key=key, kl_weight=kl_weight)

            else:
                test_loss = loss_fn(model, validation_data, validation_label_1h)
                vanilla_test_loss = loss_fn(vanilla_model, validation_data, validation_label_1h)

            val_losses.append(test_loss)
            vanilla_val_losses.append(vanilla_test_loss)

            print(f"Validation Loss at Epoch {epoch + 1}: {test_loss} Vanilla Validation Loss: {vanilla_test_loss}")

    # Plot training and test loss
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, num_epochs + 1), train_losses, label="HAE Train Loss")
    plt.plot(range(1, num_epochs + 1), vanilla_train_losses, label= "Vanilla Train Loss")

    if(validation_set is not None):
        plt.plot(range(1, num_epochs + 1, VAL_INTERVAL), val_losses, label="HAE Validation Loss", marker='o')
        plt.plot(range(1, num_epochs + 1, VAL_INTERVAL), vanilla_val_losses, label="Vanilla AE Validation Loss", marker='o')

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Training and Validation Loss")
    plt.show()

    return model, vanilla_model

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
    model, vanilla = train_fn(
        train_set=train_set,
        validation_set=validation_set, 
        model=model,
        num_epochs=num_epochs, 
        key=key,
        VAE=VAE)
    
    return model, vanilla

# for now label can only be a string, later when we train on all labels, this will be extended to also support lists
def visualize_reconstructions(model, data, VAE=False, EPOCH=0, Tag=""):

    v_data, labels = data
    v_data = jnp.array(v_data)
    labels = one_hot(labels)
    if VAE:
        logits, _, _ = model(v_data, labels)
    else:
        logits = model(v_data, labels)

    for i in range(v_data.shape[0]):
        visualize_triangle_soup(np.array(logits[i]), Tag + "_reconst-" + "_" + str(EPOCH) + "_" + str(i), multiple_angles=True, save=False)
        visualize_triangle_soup(np.array(v_data[i]), "org-"  + str(i), multiple_angles=True)
        time.sleep(0.5)

