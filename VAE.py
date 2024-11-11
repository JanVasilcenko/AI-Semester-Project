#%% Imports
from preprocessing import process_folder, load_processed_data
from grouping import greedy_grouping_batched

import jax
import jax.numpy as jnp
from jax import random
from flax import linen as nn
import math
from jax import tree_util

#%% Variables
target_triangle_count = 64
number_bins = 256

#%% VAE
# the number of mlps is hardcoded to 64 right now. TODO make this automated for different target triangle amounts. Should be easy, just keep adding 2^x aso
class Encoder(nn.Module):

    mlp_hidden_dims = [
        32,
        64,
        128,
        256,
        512,
        1024
    ]

    def setup(self):
        """Define the MLP layers."""
        mlps : list = []

        # Create MLP layers
        input_dim = 18
        for i,hidden_dim in enumerate(self.mlp_hidden_dims):
            mlps.append(nn.Dense(hidden_dim))  # Add Dense layer
            input_dim = hidden_dim  # Update the input dimension for the next layer
        self.mlps = mlps

    def greedy_grouping_batched(self, points):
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

    def __call__(self, x):
        """Apply the encoder MLPs to the input."""

        # bring x into continuous space (undo binning)
        x = (x - number_bins/2) / (number_bins/2)

        for i, mlp in enumerate(self.mlps):
            x = greedy_grouping_batched(x)
            x = mlp(x)  # Apply each MLP with its parameters to each row
            x = nn.relu(x)
        return x

class Decoder(nn.Module):

    mlp_hidden_dims = [
        1024,
        512,
        256,
        128,
        64
    ]

    def setup(self):
        """Define the MLP layers for the decoder."""
        mlps = []
        
        # Create MLP layers
        input_dim = self.mlp_hidden_dims[0]  # Starting from the first hidden dimension
        for hidden_dim in self.mlp_hidden_dims:
            mlps.append(nn.Dense(hidden_dim))  # Add Dense layer
            input_dim = hidden_dim  # Update the input dimension for the next layer
        
        # Final layer to project back to (batch_size, 18)
        mlps.append(nn.Dense(18))  # Output layer

        self.mlps = mlps

    def split_and_reshape(self, x):
        """Split each group in the batch and reshape the tensor."""
        batch_size, number_groups, features = x.shape  # Assuming x is of shape [batch_size, number_groups, features]

        # Check that features are divisible by 2 to facilitate splitting
        assert features % 2 == 0, "Features must be even to split evenly."

        # Reshape to introduce the new groups
        x = x.reshape(batch_size, number_groups * 2, features // 2)  # Reshape to [batch_size, number_groups * 2, features // 2]

        return x

    def __call__(self, x):
        """Apply the encoder MLPs to the input."""
        for i, mlp in enumerate(self.mlps):
            x = mlp(x)

            # map to [-1,1] if last layer
            if i == len(self.mlps) - 1:
                x = nn.tanh(x)
            else:
                x = nn.relu(x)

            x = self.split_and_reshape(x)

        # bin again
        bins = jnp.linspace(-1.0, 1.0, number_bins)
        
        discrete_x = jnp.digitize(x, bins) - 1
        return discrete_x


#%% Test
def test():
    # jax.tree_util.register_pytree_node(Encoder, Encoder.tree_flatten, Encoder.tree_unflatten)
    # jax.tree_util.register_pytree_node(Decoder, Decoder.tree_flatten, Decoder.tree_unflatten)
    encoder = Encoder()
    decoder = Decoder()

    output_folder = 'PreprocessedModels'
    processed_data = load_processed_data(output_folder, target_triangles=target_triangle_count)

    processed_data_jax = jnp.array(processed_data)

    encoder_params = encoder.init(jax.random.key(0), processed_data_jax)
    encoding = encoder.apply(encoder_params, processed_data_jax)

    print("Encoded successfully")
    print("Encoding shape: ", encoding.shape)

    decoder_params = decoder.init(jax.random.key(0), encoding)
    reconstructed = decoder.apply(decoder_params, encoding)

    print("Decoded successfully")
    print("Reconstructed shape: ", reconstructed.shape)

test()
# %%
