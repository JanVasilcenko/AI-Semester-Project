#%% Imports
import jax.numpy as jnp
from jax import ops
import numpy as np

TEST = False

if TEST:
    from preprocessing import process_folder, load_processed_data


def split_and_reshape(x):
    """Split each group in the batch and reshape the tensor."""
    number_groups, features = x.shape  # Assuming x is of shape [batch_size, number_groups, features]

    # Check that features are divisible by 2 to facilitate splitting
    assert features % 2 == 0, "Features must be even to split evenly."

    # Reshape to introduce the new groups
    x = x.reshape(number_groups * 2, features // 2)  # Reshape to [batch_size, number_groups * 2, features // 2]

    return x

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

    return jnp.array(pairs)
    # groups, features = points.shape
    # return points.reshape(groups // 2, features * 2)
    
def greedy_grouping_batched(points):
    """ 
    Group points within each batch element by greedily choosing the closest point 
    for each unpaired point. This function only considers distances within each 
    batch element independently.
    
    Args:
        points (jnp.ndarray): Array of shape (batch_size, n_points, n_features), 
                              where each batch element is grouped independently.
        
    Returns:
        jnp.ndarray: Array of shape (batch_size, n_points // 2, 2 * n_features) 
                     with paired points for each batch element.
    """
    batch_size, n_points, n_features = points.shape
    assert n_points % 2 == 0, "Number of points must be even for perfect pairing."

    # Initialize the mask and pairs list
    paired_mask = jnp.zeros((batch_size, n_points), dtype=bool)
    pairs = []

    # Iteratively find closest pairs within each batch element
    for _ in range(n_points // 2):
        # Compute pairwise distances for each batch element, shape: (batch_size, n_points, n_points)
        distances = jnp.sqrt(
            jnp.sum((points[:, :, None, :] - points[:, None, :, :]) ** 2, axis=-1)
        )
        # Ignore self-distances by setting diagonal to a large value
        distances += jnp.eye(n_points) * 1e10

        # Apply masking to ignore already paired points
        masked_distances = distances + jnp.where(paired_mask[:, :, None], 1e10, 0)
        masked_distances += jnp.where(paired_mask[:, None, :], 1e10, 0)

        # Find indices of the closest unpaired pair for each batch element
        min_index_flat = jnp.argmin(masked_distances.reshape(batch_size, -1), axis=-1)
        i, j = jnp.divmod(min_index_flat, n_points)

        # Stack the pairs for each batch element
        paired_points = jnp.concatenate(
            [points[jnp.arange(batch_size), i], points[jnp.arange(batch_size), j]], axis=-1
        )
        pairs.append(paired_points)

        # Update paired_mask to mark these points as paired
        paired_mask = paired_mask.at[jnp.arange(batch_size), i].set(True)
        paired_mask = paired_mask.at[jnp.arange(batch_size), j].set(True)

    # Stack all pairs for each batch element along a new dimension
    return jnp.stack(pairs, axis=1)

# %%
#%% test
if TEST:
    output_folder = 'Models\PreprocessedModels'
    target_triangle_count = 64
    bins = 256

    #%% Load data
    processed_data = load_processed_data(output_folder, target_triangles=target_triangle_count)

    processed_data_jax = jnp.array(processed_data)

    print(processed_data_jax.shape)

    #%% Group data
    grouping = greedy_grouping(processed_data_jax[0])

    assert len(grouping) == target_triangle_count/2
    assert grouping.shape[1] == processed_data_jax[0].shape[1]*2

    print(grouping.shape)

    # batch grouping

    b_grouping = greedy_grouping_batched(processed_data_jax)

    print(b_grouping.shape)