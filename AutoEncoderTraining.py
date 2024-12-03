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
NUMBER_BINS = 256
alpha = 0.3
beta = 0.3
GROUPS = Settings.TRIANGLE_TARGET_COUNT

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
    return -0.5 * jnp.sum(1 + log_var - jnp.square(mu) - jnp.exp(log_var), axis=-1)

def reparameterize(mu, log_var, key):
    std = jnp.exp(0.5 * log_var)  # Standard deviation
    eps = random.normal(key, std.shape)  # Sample noise
    return mu + eps * std  # Reparameterized sample

# %% Training step
def loss_fn(model, x, labels):
    """Compute the forward pass and loss."""
    logits = model(x, labels)
    return mse_loss(logits, x)# + alpha * edge_distance_loss(x, logits) + beta * smoothness_loss(x, logits)

def vae_loss_fn(model, x, labels, key):
    """Compute the forward pass and loss."""
    encoded_mu, encoded_log_var = model.encoder(x, labels)
    z = reparameterize(encoded_mu, encoded_log_var, key)
    decoded = model.decoder(z, labels)
    recon_loss = mse_loss(decoded, x)
    kl_loss = jnp.mean(kl_divergence(encoded_mu, encoded_log_var))
    return recon_loss + kl_loss

def train_step(model, x, labels, optimizer, opt_state, key=None, VAE=False):
    """Perform a single training step."""
    if VAE:
        loss, grads = eqx.filter_value_and_grad(vae_loss_fn)(model, x, labels, key=key)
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

    VAL_INTERVAL = 5
    train_losses = []
    val_losses = []

    # Training loop
    for epoch in range(num_epochs):
        epoch_loss = 0
        # Shuffle order of data
        key, subkey = random.split(key)
        perm = jax.random.permutation(subkey, len(train_data))
        train_data = train_data[perm]
        train_label_1h = train_label_1h[perm]
        for i in range(0, len(train_data), BATCH_SIZE):
            batch = train_data[i : i + BATCH_SIZE]
            labels = train_label_1h[i : i + BATCH_SIZE]
            
            # Perform a single training step
            if VAE:
                key, subkey = random.split(key)
                batch_loss, model, opt_state = train_step(model, batch, labels, optimizer, opt_state, key=key, VAE=VAE)
            else:
                batch_loss, model, opt_state = train_step(model, batch, labels, optimizer, opt_state)

            epoch_loss += batch_loss

        # Compute average loss for the epoch and record it
        epoch_loss /= (len(train_data) / BATCH_SIZE)
        train_losses.append(epoch_loss)
        print(f"Epoch {epoch + 1}, Loss: {epoch_loss}")

        # Calculate and record test loss every VAL_INTERVAL epochs


        if (validation_set is not None) and (epoch + 1) % VAL_INTERVAL == 0:
            if VAE:
                test_loss = vae_loss_fn(model, validation_data, validation_label_1h, key=key)
            else:
                test_loss = loss_fn(model, validation_data, validation_label_1h)

            val_losses.append(test_loss)
            print(f"Test Loss at Epoch {epoch + 1}: {test_loss}")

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
def visualize_reconstructions(model, data):

    v_data, labels = data
    v_data = jnp.array(v_data)
    labels = one_hot(labels)
    logits = model(v_data, labels)

    for i in range(v_data.shape[0]):
        visualize_triangle_soup(np.array(logits[i]), "reconst-" + str(i), multiple_angles=True)
        visualize_triangle_soup(np.array(v_data[i]), "org-"  + str(i), multiple_angles=True)
        time.sleep(0.5)


# %%
