#%% Imports
import jax.numpy as jnp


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

def mse_loss(x, x_reconstructed):
    """Reconstruction loss: Mean Squared Error."""
    return jnp.mean((x - x_reconstructed) ** 2)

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


def latent_l2_penalty(z):
    """Encourages latent variables to stay close to zero."""
    return jnp.mean(jnp.sum(z**2, axis=-1))