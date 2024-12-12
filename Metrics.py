# %% Imports
import jax.numpy as jnp
from Utils import one_hot
from jax import random
import scipy.stats as sc
from scipy.stats import wasserstein_distance

# %% Metrics
def compute_ecd(real_features, generated_features):
    """
    Compute the Earth Mover's Distance in feature space.

    Args:
        real_features (jnp.ndarray): Feature embeddings of real samples, shape (n_samples, n_features).
        generated_features (jnp.ndarray): Feature embeddings of generated samples, shape (n_samples, n_features).

    Returns:
        float: Earth Mover's Distance.
    """
    # Flatten the arrays for pairwise distance computation
    real_flat = real_features.flatten()
    generated_flat = generated_features.flatten()
    return wasserstein_distance(real_flat, generated_flat)

def gaussian_kernel(x, y, sigma=1.0):
    """
    Compute the Gaussian kernel matrix between x and y.

    Args:
        x (jnp.ndarray): Array of shape (n_samples_x, n_features).
        y (jnp.ndarray): Array of shape (n_samples_y, n_features).
        sigma (float): Bandwidth of the Gaussian kernel.

    Returns:
        jnp.ndarray: Kernel matrix of shape (n_samples_x, n_samples_y).
    """
    pairwise_dists = jnp.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)
    return jnp.exp(-pairwise_dists / (2 * sigma ** 2))

def mmd_loss(z, prior_samples, sigma=1.0):
    """Maximum Mean Discrepancy loss."""
    batch_size = z.shape[0]
    k_z_z = gaussian_kernel(z, z, sigma)
    k_z_prior = gaussian_kernel(z, prior_samples, sigma)
    k_prior_prior = gaussian_kernel(prior_samples, prior_samples, sigma)
    mmd = (
        jnp.sum(k_z_z) / (batch_size ** 2)
        + jnp.sum(k_prior_prior) / (batch_size ** 2)
        - 2 * jnp.sum(k_z_prior) / (batch_size ** 2)
    )
    return mmd

def compute_fid(real_features, generated_features):
    """FrÃ©chet Inception Distance (simplified)."""
    mean_real = jnp.mean(real_features, axis=0)
    mean_generated = jnp.mean(generated_features, axis=0)
    cov_real = jnp.cov(real_features, rowvar=False)
    cov_generated = jnp.cov(generated_features, rowvar=False)
    mean_diff = jnp.sum((mean_real - mean_generated) ** 2)
    cov_mean = jnp.linalg.norm(cov_real + cov_generated)
    return mean_diff + cov_mean

def compute_1nna(real_samples, generated_samples):
    """1-Nearest Neighbor Accuracy."""
    # Ensure shapes are consistent
    real_samples = jnp.squeeze(real_samples, axis=1) if real_samples.ndim > 2 else real_samples
    generated_samples = jnp.squeeze(generated_samples, axis=1) if generated_samples.ndim > 2 else generated_samples

    all_samples = jnp.concatenate([real_samples, generated_samples], axis=0)
    labels = jnp.concatenate(
        [jnp.zeros(len(real_samples)), jnp.ones(len(generated_samples))]
    )
    pairwise_dists = jnp.sum((all_samples[:, None, :] - all_samples[None, :, :]) ** 2, axis=-1)
    nearest_neighbors = jnp.argmin(pairwise_dists + jnp.eye(len(all_samples)) * 1e6, axis=-1)
    predicted_labels = labels[nearest_neighbors]
    accuracy = jnp.mean(predicted_labels[: len(real_samples)] == 0) + jnp.mean(
        predicted_labels[len(real_samples):] == 1
    )
    return accuracy / 2

# Evaluation logic
def evaluate_model(model, data, latent_size, VAE):
    v_data, labels = data
    v_data = jnp.array(v_data)
    labels = one_hot(labels)
    key = random.PRNGKey(0)

    if VAE:
        mean, logvar = model.encoder(v_data, labels)
        z_real = model.reparameterize(mean, logvar)
    else:
        z_real = model.encoder(v_data, labels)

    if z_real.shape[1] == 1:  # Check if the second dimension is size 1
        z_real = jnp.squeeze(z_real, axis=1)  # Remove the singleton dimension

    z_generated = random.normal(key, (len(v_data), latent_size))

    # Compute MMD
    mmd = mmd_loss(z_real, z_generated)
    print(f"MMD: {mmd}")

        # Compute 1-NNA
    nna_score = compute_1nna(z_real, z_generated)
    print(f"1-NNA: {nna_score}")

    ecd_score = compute_ecd(z_real, z_generated)
    print(f"ECD: {ecd_score}")

    # Compute FID
    fid = compute_fid(z_real, z_generated)
    print(f"FID: {fid}")
