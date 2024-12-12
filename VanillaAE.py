# %% Imports
import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx
import equinox.nn as nn
from jax import random, vmap
from Settings import Settings
from EquinoxAE import MLP

from grouping import greedy_grouping, split_and_reshape

import warnings
warnings.filterwarnings("ignore")

# %% Variables
DEBUG = False

def debug(*args):
    if DEBUG:
        print(str(args))

class EncoderLayer(eqx.Module):
    func: callable = eqx.static_field()
    mlp: MLP

    def __init__(self, func, mlp):
        self.func = func
        self.mlp = mlp

class VanillaEncoder(eqx.Module):
    layers: list  # List of EncoderLayer instances
    label_dim: int = eqx.static_field()
    latent_dim: int

    mean_mlp : MLP
    logvar_mlp : MLP

    def __init__(self, input_dims, output_dims, key, label_dim):
        keys = random.split(key, len(input_dims))
        self.layers = []
        self.label_dim = label_dim  # Store label_dim for use in __call__
        self.latent_dim = output_dims[-1]

        for i, (in_dim, out_dim, k) in enumerate(zip(input_dims, output_dims, keys)):
            input_dims[i] = Settings.VANILLA_HIDDEM_DIM
            output_dims[i] = Settings.VANILLA_HIDDEM_DIM

        input_dims[0] = 128 * 9
        output_dims[-1] = Settings.LATENT_DIM

        # Adjust the input dimension of the first MLP to include label_dim
        mlp_first = MLP([input_dims[0] + label_dim, output_dims[0]], key=keys[0])
        layer_first = EncoderLayer(func=None, mlp=mlp_first)
        self.layers.append(layer_first)

        self.mean_mlp = MLP([output_dims[-1], self.latent_dim], key=keys[-1])
        self.logvar_mlp = MLP([output_dims[-1], self.latent_dim], key=keys[-1])

        # Subsequent layers do not include label_dim
        for in_dim, out_dim, k in zip(input_dims[1:], output_dims[1:], keys[1:]):
            mlp = MLP([in_dim, out_dim], key=k)
            layer = EncoderLayer(func=None, mlp=mlp)
            self.layers.append(layer)

    def __call__(self, x, labels):
        # x is of shape (batch_size, groups, features)
        # labels is of shape (batch_size, label_dim)

        def apply_layers(x_sample, label_sample):
            # x_sample is of shape (groups, features)
            # label_sample is of shape (label_dim,)

            # Concatenate labels to each group in the first layer
            x_sample = jnp.concatenate([x_sample, label_sample], axis=-1)
            
            debug("Encoder in data shape: ", x_sample.shape)
            
            # x_sample = vmap(self.layers[0].mlp)(x_sample)
            # x_sample = self.layers[0].func(x_sample)

            # Process subsequent layers without labels
            for layer in self.layers:
                x_sample = layer.mlp(x_sample)

            return x_sample

        # reshape x so it is flattened
        x = x.reshape(x.shape[0], -1)

        # Apply the layers using vmap over the batch dimension
        x = vmap(apply_layers)(x, labels)

        # mean = vmap(self.mean_mlp)(x, activation_fn=None)  # Apply mean_mlp to each group in every batch
        # logvar = vmap(self.logvar_mlp)(x, activation_fn=None)  # Apply logvar_mlp to each group in every batch
        
        # # Clip logvar to prevent extreme values
        # logvar = jnp.clip(logvar, -10.0, 10.0)
        
        # return mean, logvar
        
        return x
    
class DecoderLayer(eqx.Module):
    func: callable = eqx.static_field()
    mlp: MLP

    def __init__(self, func, mlp):
        self.func = func
        self.mlp = mlp

class VanillaDecoder(eqx.Module):
    layers: list  # List of DecoderLayer instances
    label_dim: int = eqx.static_field()

    def __init__(self, input_dims, output_dims, key, label_dim):
        keys = random.split(key, len(input_dims))
        self.layers = []
        self.label_dim = label_dim  # Store label_dim for use in __call__

        for i, (in_dim, out_dim, k) in enumerate(zip(input_dims, output_dims, keys)):
            input_dims[i] = Settings.VANILLA_HIDDEM_DIM
            output_dims[i] = Settings.VANILLA_HIDDEM_DIM
        
        input_dims[0] = Settings.LATENT_DIM
        output_dims[-1] = 128 * 9

        # Adjust the input dimension of the first MLP to include label_dim
        mlp_first = MLP([input_dims[0] + label_dim, output_dims[0]], key=keys[0])
        layer_first = DecoderLayer(func=None, mlp=mlp_first)
        self.layers.append(layer_first)

        # Subsequent layers do not include label_dim
        for in_dim, out_dim, k in zip(input_dims[1:], output_dims[1:], keys[1:]):
            mlp = MLP([in_dim, out_dim], key=k)
            layer = DecoderLayer(func=None, mlp=mlp)
            self.layers.append(layer)

    def __call__(self, x, labels=None):
        debug("Decoder start")
        def apply_layers(x_sample, label_sample=None):
            # x_sample is of shape (groups, features)
            # label_sample is of shape (label_dim,)

            # dirty, but if we dont pass labels, it is the generator that has them in its output already
            if label_sample is not None:
                # Concatenate labels to each group in the first layer
                x_sample = jnp.concatenate([x_sample, label_sample], axis=-1)
            
            # Process subsequent layers without labels
            for layer in self.layers:
                x_sample = layer.mlp(x_sample)
            return x_sample

        debug(x.shape)
        debug(labels.shape)
        # Apply the layers using vmap over the batch dimension
        x = vmap(apply_layers)(x, labels)#
        
        # reshape x back to 128, 9
        x = x.reshape(x.shape[0], 128, 9)

        debug("Decoder done")
        return x

class VanillaAutoencoder(eqx.Module):
    encoder: VanillaEncoder
    decoder: VanillaDecoder

    def __init__(self, key, label_dim):
        
        dimensions = Settings.DIMENSIONS
        encoder_in_dims=dimensions["ENCODER_INPUT_DIMS"] 
        encoder_out_dims=dimensions["ENCODER_OUTPUT_DIMS"]
        decoder_in_dims=dimensions["DECODER_INPUT_DIMS"]
        decoder_out_dims=dimensions["DECODER_OUTPUT_DIMS"]

        encoder_in_dims[0] = 128 * 9
        for i, out_dim in enumerate(encoder_out_dims[:-1]):
            encoder_out_dims[i] = out_dim * 2

        key1, key2 = random.split(key)
        self.encoder = VanillaEncoder(
            input_dims=encoder_in_dims,
            output_dims=encoder_out_dims,
            key=key1,
            label_dim=label_dim
        )
        self.decoder = VanillaDecoder(
            input_dims=decoder_in_dims,
            output_dims=decoder_out_dims,
            key=key2,
            label_dim=label_dim
        )

    def __call__(self, x, labels):
        # Encode to latent space
        # mean, logvar = self.encoder(x, labels)
        # z = self.reparameterize(mean, logvar)
        encoded = self.encoder(x, labels)
        # Decode from latent space
        decoded = self.decoder(encoded, labels)
        # return decoded, mean, logvar
        return decoded
    
    def reparameterize(self, mean, logvar):
        """Applies the reparameterization trick: z = mean + eps * sqrt(var)."""
        eps = random.normal(key=random.PRNGKey(0), shape=mean.shape)

        # Clip logvar to avoid extremely large values causing instability
        logvar = jnp.clip(logvar, -10.0, 10.0)  # Example clip range, adjust as needed

        # Standard deviation = sqrt(exp(logvar)), using jnp.exp to avoid overflow/underflow
        std = jnp.exp(0.5 * logvar)
        
        # Clip the standard deviation to avoid extreme values (too large or small)
        std = jnp.clip(std, 1e-6, 1e6)  # Clamp std to be in a reasonable range

        # Apply the reparameterization trick
        return mean + eps * std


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
    autoencoder = VanillaAutoencoder(
        key=subkey,
        label_dim=label_dim
    )

    # Perform a forward pass
    decoded = autoencoder(x, labels_one_hot)

    # Compute the reconstruction loss (Mean Squared Error)
    loss = jnp.mean((decoded - x) ** 2)

    print(f"Reconstruction Loss: {loss.item():.6f}")
    # %%
