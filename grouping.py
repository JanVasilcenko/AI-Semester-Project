#%% Imports
import jax.numpy as jnp
from jax import ops
import numpy as np

def greedy_grouping(points):
    """ Group triangles by greedyly choosing the closest triangle for each unpaired triangle. O(n²)"""

    n_points = points.shape[0]
    assert n_points % 2 == 0, "Number of points must be even for perfect pairing."

    # Compute pairwise distances using broadcasting
    distances = jnp.sqrt(
        jnp.sum((points[:, None, :] - points[None, :, :]) ** 2, axis=-1)
    )
    # Set self-distances to a large value to ignore them
    distances += jnp.eye(n_points) * 1e10

    # Mask to keep track of paired points
    paired_mask = jnp.zeros(n_points, dtype=bool)
    pairs = []
    pairs_indices = []

    # Iteratively find closest pairs
    for _ in range(n_points // 2):
        # Find the minimum distance among unpaired points
        masked_distances = distances + jnp.where(paired_mask, 1e10, 0)[:, None]
        masked_distances += jnp.where(paired_mask, 1e10, 0)[None, :]

        # Find the indices of the closest unpaired pair
        min_index_flat = jnp.argmin(masked_distances)
        i, j = jnp.divmod(min_index_flat, n_points)

        # Add the pair and update the mask
        pairs_indices.append((i, j))
        pairs.append(jnp.concatenate([points[i], points[j]]))
        paired_mask = paired_mask.at[i].set(True)
        paired_mask = paired_mask.at[j].set(True)

    return jnp.array(pairs)#, jnp.array(pairs_indices)

# %%
#%% test
output_folder = 'PreprocessedModels'
target_triangle_count = 64

#%% Load data
processed_data = load_processed_data(output_folder, target_triangles=target_triangle_count)

processed_data_jax = jnp.array(processed_data)

print(processed_data_jax.shape)

#%% Group data
grouping = greedy_grouping(processed_data_jax[0])

assert len(grouping) == target_triangle_count/2
assert grouping.shape[1] == processed_data_jax[0].shape[1]*2

print(grouping.shape)