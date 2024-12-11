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

from Utils import one_hot
from EquinoxAE import Autoencoder
from VAE import VariationalAutoencoder
from VanillaAE import VanillaAutoencoder

from VisualizeOBJ import visualize_triangle_soup
from preprocessing import load_processed_data, process_folder

from Settings import Settings
from optax import cosine_decay_schedule

BATCH_SIZE = 100
FEATURES = 9
NUMBER_BINS = 256
alpha = 0.3
beta = 0.3
GROUPS = Settings.TRIANGLE_TARGET_COUNT
CYCLE_LENGTH = 50  # Number of epochs per cycle
MAX_BETA = Settings.MAX_BETA  # Maximum KL weight


def mse_loss(x, x_reconstructed):
    """Reconstruction loss: Mean Squared Error."""
    return jnp.mean((x - x_reconstructed) ** 2)

def chamfer_distance(points1, points2):
        # Compute pairwise distances
        diff = jnp.expand_dims(points1, axis=2) - jnp.expand_dims(points2, axis=1)  # Shape: (batch_size, num_points, num_points, dim)
        distances = jnp.sum(diff**2, axis=-1)  # Shape: (batch_size, num_points, num_points)

        # For each point in points1, find the nearest neighbor in points2
        min_distances1 = jnp.min(distances, axis=-1)  # Shape: (batch_size, num_points)

        # For each point in points2, find the nearest neighbor in points1
        min_distances2 = jnp.min(distances, axis=-2)  # Shape: (batch_size, num_points)

        # Sum both directions and average over the batch
        chamfer_dist = jnp.mean(min_distances1) + jnp.mean(min_distances2)
        return chamfer_dist

def gaussian_kernel(x, y, sigma):
    """
    Computes the Gaussian kernel between two tensors x and y.

    Args:
        x: Tensor of shape (batch_size, 1, features)
        y: Tensor of shape (batch_size, 1, features)
        sigma: Kernel bandwidth (scalar)

    Returns:
        Tensor of shape (batch_size, batch_size) representing pairwise Gaussian kernel values.
    """
    # Remove singleton dimensions for pairwise computation
    x = x.squeeze(axis=1)  # Shape (batch_size, features)
    y = y.squeeze(axis=1)  # Shape (batch_size, features)
    
    # Compute pairwise squared distances
    x_norm = jnp.sum(x**2, axis=-1, keepdims=True)  # Shape (batch_size, 1)
    y_norm = jnp.sum(y**2, axis=-1, keepdims=True).T  # Shape (1, batch_size)
    pairwise_dists = x_norm + y_norm - 2 * jnp.dot(x, y.T)  # Shape (batch_size, batch_size)

    # Apply Gaussian kernel
    return jnp.exp(-pairwise_dists / (2 * sigma**2))

def mmd_loss(z, prior_samples, sigma=1.0):
    """Maximum Mean Discrepancy loss."""
    batch_size = z.shape[0]
    k_z_z = gaussian_kernel(z, z, sigma)
    k_z_prior = gaussian_kernel(z, prior_samples, sigma)
    k_prior_prior = gaussian_kernel(prior_samples, prior_samples, sigma)

    # MMD formula: Expectation over the kernels
    mmd = (
        jnp.sum(k_z_z) / (batch_size ** 2)
        + jnp.sum(k_prior_prior) / (batch_size ** 2)
        - 2 * jnp.sum(k_z_prior) / (batch_size ** 2)
    )
    return mmd

def wasserstein_loss(x, x_reconstructed, z, prior_samples, lambda_reg=10.0, sigma=1.0):
    """Compute Wasserstein loss for an autoencoder."""
    recon_loss = mse_loss(x, x_reconstructed)  # Reconstruction loss
    reg_loss = mmd_loss(z, prior_samples, sigma)  # Regularization term
    return recon_loss + lambda_reg * reg_loss

# %% Loss function
def mse_loss(logits, labels):
    # custom error that regulates distance within triangles
    return jnp.mean((labels - logits) ** 2)

def edge_distance_loss(original, reconstructed):
    # Reshape to (batch_size, triangle_count, 3, 3): each triangle has 3 vertices (x, y, z)
    original = original.reshape(original.shape[0], original.shape[1], 3, 3)
    reconstructed = reconstructed.reshape(reconstructed.shape[0], reconstructed.shape[1], 3, 3)

    # Compute edge lengths for each triangle
    def triangle_edges(vertices):
        v1, v2, v3 = vertices[:, :, 0], vertices[:, :, 1], vertices[:, :, 2]
        edge1 = jnp.linalg.norm(v1 - v2, axis=-1)
        edge2 = jnp.linalg.norm(v2 - v3, axis=-1)
        edge3 = jnp.linalg.norm(v3 - v1, axis=-1)
        return edge1, edge2, edge3

    orig_edges = triangle_edges(original)
    recon_edges = triangle_edges(reconstructed)

    # Sum squared differences of edge lengths
    edge_loss = sum(jnp.mean((o - r) ** 2) for o, r in zip(orig_edges, recon_edges))
    return edge_loss

def smoothness_loss(original, reconstructed):

    def compute_normals(triangles):
        v1 = triangles[:, :, :3]  # Vertex 1
        v2 = triangles[:, :, 3:6]  # Vertex 2
        v3 = triangles[:, :, 6:]  # Vertex 3

        # Edge vectors
        edge1 = v2 - v1
        edge2 = v3 - v1

        # Compute normals
        normals = jnp.cross(edge1, edge2)
        return jnp.linalg.norm(normals, axis=-1)

    orig_normals = compute_normals(original.reshape(original.shape[0], original.shape[1], 9))
    recon_normals = compute_normals(reconstructed.reshape(reconstructed.shape[0], reconstructed.shape[1], 9))

    # Cosine similarity between normals
    cos_similarity = jnp.sum(orig_normals * recon_normals, axis=-1) / (
        jnp.linalg.norm(orig_normals, axis=-1) * jnp.linalg.norm(recon_normals, axis=-1)
    )
    angular_diff = 1 - cos_similarity  # 1 - cosine similarity gives the difference
    return jnp.mean(angular_diff)

def kl_divergence(mu, log_var):
    # KL divergence between N(mu, sigma^2) and N(0, 1)
    return -0.5 * jnp.sum(1 + log_var - jnp.square(mu) - jnp.exp(jnp.clip(log_var, -10, 10)), axis=-1)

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
    blocking_epochs = Settings.EPOCH_NUMBER/2
    if epoch < blocking_epochs:
        return 0

    cycle_position = ((epoch - blocking_epochs) % CYCLE_LENGTH) / CYCLE_LENGTH
    return MAX_BETA * max(0, (1 - abs(2 * cycle_position - 1)))

# %% Training step
def loss_fn(model, x, labels):
    """Compute the forward pass and loss."""
    logits = model(x, labels)
    return mse_loss(logits, x)# + alpha * edge_distance_loss(x, logits) + beta * smoothness_loss(x, logits)

def latent_l2_penalty(z):
    """Encourages latent variables to stay close to zero."""
    return jnp.mean(jnp.sum(z**2, axis=-1))

def vae_loss_fn(model, x, labels, key, kl_weight=1.0, lambda_reg=10.0, sigma=1.0):
    """Compute the forward pass and loss for the VAE with Wasserstein regularization."""
    # Forward pass
    encoded_mu, encoded_log_var = model.encoder(x, labels)
    z = reparameterize(encoded_mu, encoded_log_var, key)
    decoded = model.decoder(z, labels)
    
    # Reconstruction loss
    recon_loss = mse_loss(decoded, x)
    #recon_loss = chamfer_distance(decoded, x)  
    
    # Wasserstein loss via MMD
    prior_samples = random.normal(key, z.shape)  # Prior samples (e.g., Gaussian)
    wasserstein_reg = mmd_loss(z, prior_samples, sigma=sigma)  # Compute MMD regularization
    l2_penalty = latent_l2_penalty(z)

    total_loss = recon_loss + kl_weight * wasserstein_reg# + Settings.L2_PENALTY_WEIGHT * l2_penalty

    # Optional debug prints
    jax.debug.print("Recon Loss: {0} - Wasserstein Reg: {1} - Total Loss: {2} - KL weight: {3}", 
                    recon_loss, wasserstein_reg, total_loss, kl_weight)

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

def random_scale(points, scale_range=(0.7, 1.3), key=None):
    scale = random.uniform(key, shape=(), minval=scale_range[0], maxval=scale_range[1])
    return points * scale

def random_noise(points, stddev=0.01, key=None):
    noise = random.normal(key, shape=points.shape) * stddev
    return points + noise

def random_translate(points, translate_range=(-0.1, 0.1), key=None):
    # Generate translation vector for x, y, z
    translation = random.uniform(key, shape=(3,), minval=translate_range[0], maxval=translate_range[1])
    # Apply translation to each point in the triangle
    translated_points = points.reshape(-1, 3) + translation  # Reshape to (N*3, 3), apply translation
    return translated_points.reshape(-1, 9)

def augment_data(points, key):
    key, subkey = random.split(key)
    points = random_scale(points, key=subkey)  # Random Scaling
    key, subkey = random.split(key)
    points = random_noise(points, key=subkey)  # Random Noise
    key, subkey = random.split(key)
    points = random_translate(points, key=subkey)  # Random Translation
    return points

# %% Main Training Loop

def train_fn(train_set, validation_set, model, num_epochs, key, VAE=False):
    """Train the autoencoder model and plot training and test loss."""

    vanilla_model = VanillaAutoencoder(
        key=key,
        label_dim=Settings.LABEL_DIM
    )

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
            # batch = jax.vmap(augment_data)(batch, subkeys)

            labels = train_label_1h[i : i + BATCH_SIZE]
            
            # Perform a single training step
            if VAE:
                key, subkey = random.split(key)
                batch_loss, model, opt_state = train_step(model, batch, labels, optimizer, opt_state, key=key, VAE=VAE, kl_weight=kl_weight)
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

        print(f"Epoch {epoch + 1}, Loss: {epoch_loss}, KL_Weight: {kl_weight}, Vanilla Loss: {vanilla_epoch_loss}")

        # Calculate and record test loss every VAL_INTERVAL epochs
        if (validation_set is not None) and (epoch + 1) % VAL_INTERVAL == 0:
            if VAE:
                test_loss = vae_loss_fn(model, validation_data, validation_label_1h, key=key, kl_weight=kl_weight)
            else:
                test_loss = loss_fn(model, validation_data, validation_label_1h)
                vanilla_test_loss = loss_fn(vanilla_model, validation_data, validation_label_1h)

            val_losses.append(test_loss)
            vanilla_val_losses.append(vanilla_test_loss)

            print(f"Validation Loss at Epoch {epoch + 1}: {test_loss}")

    # Plot training and test loss
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, num_epochs + 1), train_losses, label="HAE MSE")
    plt.plot(range(1, num_epochs + 1), vanilla_train_losses, label= "Vanilla AE MSE")

    if(validation_set is not None):
        plt.plot(range(1, num_epochs + 1, VAL_INTERVAL), val_losses, label="HAE Validation Loss", marker='o')
        plt.plot(range(1, num_epochs + 1, VAL_INTERVAL), vanilla_val_losses, label="Vanilla AE Validation Loss", marker='o')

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
def visualize_reconstructions(model, data, VAE=False, EPOCH=0):

    v_data, labels = data
    v_data = jnp.array(v_data)
    labels = one_hot(labels)
    if VAE:
        logits, _, _ = model(v_data, labels)
    else:
        logits = model(v_data, labels)

    for i in range(v_data.shape[0]):
        visualize_triangle_soup(np.array(logits[i]), "reconst-" + "_" + str(EPOCH) + "_" + str(i), multiple_angles=False, save=False)
        visualize_triangle_soup(np.array(v_data[i]), "org-"  + str(i), multiple_angles=True)
        time.sleep(0.5)

