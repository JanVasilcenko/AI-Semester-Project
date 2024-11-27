# %% Imports
import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx
from jax import random, vmap
from Settings import Settings
import os

from grouping import greedy_grouping, split_and_reshape

import warnings
warnings.filterwarnings("ignore")

# %% Variables
DEBUG = False

# %% Define MLP, Encoder, Decoder, and Autoencoder with Equinox

def debug(*args):
    if DEBUG:
        print(str(args))

class MLP(eqx.Module):
    layers: list

    def __init__(self, dims, key):
        keys = random.split(key, len(dims) - 1)
        self.layers = [
            eqx.nn.Linear(in_dim, out_dim, key=k)
            for in_dim, out_dim, k in zip(dims[:-1], dims[1:], keys)
        ]

    def __call__(self, x):
        for i, layer in enumerate(self.layers[:-1]):
            x = jax.nn.tanh(layer(x))
        
        x = self.layers[-1](x)
        return x

class EncoderLayer(eqx.Module):
    func: callable = eqx.static_field()
    mlp: MLP

    def __init__(self, func, mlp):
        self.func = func
        self.mlp = mlp

class Encoder(eqx.Module):
    layers: list  # List of EncoderLayer instances
    label_dim: int = eqx.static_field()

    def __init__(self, input_dims, output_dims, key, label_dim):
        keys = random.split(key, len(input_dims))
        self.layers = []
        self.label_dim = label_dim  # Store label_dim for use in __call__

        # Adjust the input dimension of the first MLP to include label_dim
        mlp_first = MLP([input_dims[0] + label_dim * 2, output_dims[0]], key=keys[0])
        layer_first = EncoderLayer(func=greedy_grouping, mlp=mlp_first)
        self.layers.append(layer_first)

        # Subsequent layers do not include label_dim
        for in_dim, out_dim, k in zip(input_dims[1:], output_dims[1:], keys[1:]):
            mlp = MLP([in_dim, out_dim], key=k)
            layer = EncoderLayer(func=greedy_grouping, mlp=mlp)
            self.layers.append(layer)

    def __call__(self, x, labels):
        # x is of shape (batch_size, groups, features)
        # labels is of shape (batch_size, label_dim)

        def apply_layers(x_sample, label_sample):
            # x_sample is of shape (groups, features)
            # label_sample is of shape (label_dim,)

            # Concatenate labels to each group in the first layer
            label_repeated = jnp.repeat(label_sample[None, :], x_sample.shape[0], axis=0)
            x_sample = jnp.concatenate([x_sample, label_repeated], axis=-1)
            
            debug("Encoder in data shape: ", x_sample.shape)
            
            # x_sample = vmap(self.layers[0].mlp)(x_sample)
            # x_sample = self.layers[0].func(x_sample)

            # Process subsequent layers without labels
            for layer in self.layers:
                debug("Before grouping: ", x_sample.shape)
                x_sample = layer.func(x_sample)
                debug("After grouping: ", x_sample.shape)
                x_sample = vmap(layer.mlp)(x_sample)
            return x_sample

        # Apply the layers using vmap over the batch dimension
        x = vmap(apply_layers)(x, labels)
        debug("Encoder done")
        return x
    
    def get_GAN_traindata(self, x, labels):
        encoded = self.__call__(x, labels)
        labels = jnp.expand_dims(labels, axis=1)
        encoded_with_label = jnp.concatenate([encoded, labels], axis=-1)
        return encoded_with_label

class DecoderLayer(eqx.Module):
    func: callable = eqx.static_field()
    mlp: MLP

    def __init__(self, func, mlp):
        self.func = func
        self.mlp = mlp

class Decoder(eqx.Module):
    layers: list  # List of DecoderLayer instances
    label_dim: int = eqx.static_field()

    def __init__(self, input_dims, output_dims, key, label_dim):
        keys = random.split(key, len(input_dims))
        self.layers = []
        self.label_dim = label_dim  # Store label_dim for use in __call__

        # Adjust the input dimension of the first MLP to include label_dim
        mlp_first = MLP([input_dims[0] + label_dim, output_dims[0]], key=keys[0])
        layer_first = DecoderLayer(func=split_and_reshape, mlp=mlp_first)
        self.layers.append(layer_first)

        # Subsequent layers do not include label_dim
        for in_dim, out_dim, k in zip(input_dims[1:], output_dims[1:], keys[1:]):
            mlp = MLP([in_dim, out_dim], key=k)
            layer = DecoderLayer(func=split_and_reshape, mlp=mlp)
            self.layers.append(layer)

    def __call__(self, x, labels=None):
        debug("Decoder start")

        def apply_layers(x_sample, label_sample=None):
            # x_sample is of shape (groups, features)
            # label_sample is of shape (label_dim,)

            # dirty, but if we dont pass labels, it is the generator that has them in its output already
            if label_sample is not None:
                # Concatenate labels to each group in the first layer
                label_repeated = jnp.repeat(label_sample[None, :], x_sample.shape[0], axis=0)
                x_sample = jnp.concatenate([x_sample, label_repeated], axis=-1)
            
            x_sample = vmap(self.layers[0].mlp)(x_sample)
            x_sample = self.layers[0].func(x_sample)

            # Process subsequent layers without labels
            for layer in self.layers[1:]:
                x_sample = vmap(layer.mlp)(x_sample)
                debug("Before splitting: ", x_sample.shape)
                x_sample = layer.func(x_sample)
                debug("After splitting: ", x_sample.shape)
            return x_sample

        debug(x.shape)
        debug(labels.shape)
        # Apply the layers using vmap over the batch dimension
        x = vmap(apply_layers)(x, labels)
        debug("Decoder done")
        return x

class Config(eqx.Module):
    target_triangles: int
    learning_rate: float
    dimensions: dict[str, jnp.ndarray]  

    def __init__(self, learning_rate: float, target_triangles: int, dims={}):
        self.learning_rate = learning_rate
        self.target_triangles = target_triangles
        # Convert dimensions into JAX-compatible arrays
        self.dimensions = {k: jnp.array(v) for k, v in (dims or Settings.DIMENSIONS).items()}

    @classmethod
    def default(cls):
        default_dims = Settings.DIMENSIONS
        return cls(
            learning_rate=Settings.LEARNING_RATE,
            target_triangles=Settings.TRIANGLE_TARGET_COUNT,
            dims=default_dims
        )
# Legacy version before config module
class OldAutoencoder(eqx.Module):
    encoder: Encoder
    decoder: Decoder

class Autoencoder(eqx.Module):
    encoder: Encoder
    decoder: Decoder
    config: Config
    
    def __init__(self, key, label_dim, config=None):
        self.config = config or Config.default()  # Use provided config or default
        
        # Extract dimensions from the config
        dimensions = self.config.dimensions
        encoder_in_dims = dimensions["ENCODER_INPUT_DIMS"]
        encoder_out_dims = dimensions["ENCODER_OUTPUT_DIMS"]
        decoder_in_dims = dimensions["DECODER_INPUT_DIMS"]
        decoder_out_dims = dimensions["DECODER_OUTPUT_DIMS"]

        key1, key2 = random.split(key)
        self.encoder = Encoder(
            input_dims=encoder_in_dims,
            output_dims=encoder_out_dims,
            key=key1,
            label_dim=label_dim
        )
        self.decoder = Decoder(
            input_dims=decoder_in_dims,
            output_dims=decoder_out_dims,
            key=key2,
            label_dim=label_dim
        )
        
    def __call__(self, x, labels):
        encoded = self.encoder(x, labels)
        decoded = self.decoder(encoded, labels)
        return decoded
    
    def get_GAN_traindata(self, x, labels):
        return self.encoder.get_GAN_traindata(x, labels)
    
    """dimensions = Settings.DIMENSIONS
        encoder_in_dims=dimensions["ENCODER_INPUT_DIMS"] 
        encoder_out_dims=dimensions["ENCODER_OUTPUT_DIMS"]
        decoder_in_dims=dimensions["DECODER_INPUT_DIMS"]
        decoder_out_dims=dimensions["DECODER_OUTPUT_DIMS"]"""

if DEBUG:
    import jax
    import jax.numpy as jnp
    import numpy as np
    import equinox as eqx
    from jax import random, vmap

    # Assuming the modified autoencoder code is already defined above
    # If not, ensure you have the Autoencoder, Encoder, Decoder classes defined as per the previous code.

    # Set random seed for reproducibility
    key = random.PRNGKey(42)

    # Parameters
    batch_size = 8         # Number of samples in a batch
    num_groups = 128        # Number of groups (e.g., triangles in your data)
    features = 9 # Dimension of features per group
    label_dim = 4          # Number of classes (e.g., 'tree', 'gun', 'flower', 'chairs')

    # Generate random input data x of shape (batch_size, num_groups, features)
    key, subkey = random.split(key)
    x = random.normal(subkey, (batch_size, num_groups, features))

    # Generate random integer labels y in the range [0, label_dim - 1]
    key, subkey = random.split(key)
    y = random.randint(subkey, (batch_size,), minval=0, maxval=label_dim)

    # One-hot encode the labels
    labels_one_hot = jax.nn.one_hot(y, label_dim)  # Shape: (batch_size, label_dim)

    # Initialize the autoencoder
    key, subkey = random.split(key)
    autoencoder = Autoencoder(
        key=subkey,
        label_dim=label_dim
    )

    # Perform a forward pass
    decoded = autoencoder(x, labels_one_hot)

    # Compute the reconstruction loss (Mean Squared Error)
    loss = jnp.mean((decoded - x) ** 2)

    print(f"Reconstruction Loss: {loss.item():.6f}")
    # %%
