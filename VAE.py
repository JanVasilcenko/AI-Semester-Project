# %%
# import jax
import jax.numpy as jnp
from jax import random, vmap
import equinox as eqx
from EquinoxAE import MLP, EncoderLayer, DecoderLayer
from grouping import greedy_grouping, split_and_reshape
from Settings import Settings

class VAEEncoder(eqx.Module):
    """Encoder for the VAE that outputs mean and log-variance for a latent space."""
    layers: list  # List of EncoderLayer instances
    label_dim: int = eqx.static_field()
    latent_dim: int

    mean_mlp : MLP
    logvar_mlp : MLP

    def __init__(self, input_dims, output_dims, key, label_dim):
        keys = random.split(key, len(input_dims) + 1)
        self.layers = []
        self.label_dim = label_dim  # Store label_dim for use in __call__
        self.latent_dim = output_dims[-1]

        # Adjust the input dimension of the first MLP to include label_dim
        mlp_first = MLP([input_dims[0] + label_dim * 2, output_dims[0]], key=keys[0])
        layer_first = EncoderLayer(func=greedy_grouping, mlp=mlp_first)
        self.layers.append(layer_first)

        # Subsequent layers do not include label_dim
        for in_dim, out_dim, k in zip(input_dims[1:], output_dims[1:], keys[1:-1]):
            mlp = MLP([in_dim, out_dim], key=k)
            layer = EncoderLayer(func=greedy_grouping, mlp=mlp)
            self.layers.append(layer)

        # Final MLP to produce mean and log-variance
        self.mean_mlp = MLP([output_dims[-1], self.latent_dim], key=keys[-1])
        self.logvar_mlp = MLP([output_dims[-1], self.latent_dim], key=keys[-1])

    def __call__(self, x, labels):
        # x is of shape (batch_size, groups, features)
        # labels is of shape (batch_size, label_dim)
        def apply_layers(x_sample, label_sample):
            # Concatenate labels to each group in the first layer
            label_repeated = jnp.repeat(label_sample[None, :], x_sample.shape[0], axis=0)
            x_sample = jnp.concatenate([x_sample, label_repeated], axis=-1)
            
            # Process through layers
            for layer in self.layers:
                x_sample = layer.func(x_sample)
                x_sample = vmap(layer.mlp)(x_sample)
            return x_sample

        # Apply the layers using vmap over the batch dimension
        x = vmap(apply_layers)(x, labels)

        mean = vmap(vmap(self.mean_mlp))(x, activation_fn=None)  # Apply mean_mlp to each group in every batch
        logvar = vmap(vmap(self.logvar_mlp))(x, activation_fn=None)  # Apply logvar_mlp to each group in every batch
        
        # Clip logvar to prevent extreme values
        logvar = jnp.clip(logvar, -10.0, 10.0)
        
        return mean, logvar

class VAEDecoder(eqx.Module):
    """Decoder for the VAE."""
    layers: list  # List of DecoderLayer instances
    label_dim: int = eqx.static_field()

    def __init__(self, input_dims, output_dims, key, label_dim):
        keys = random.split(key, len(input_dims))
        self.layers = []
        self.label_dim = label_dim  # Store label_dim for use in __call__

        # Adjust the input dimension of the first MLP to include label_dim
        mlp_first = MLP([input_dims[0] + label_dim, output_dims[0]], key=keys[0], dropout=0.0)
        layer_first = DecoderLayer(func=split_and_reshape, mlp=mlp_first)
        self.layers.append(layer_first)

        # Subsequent layers do not include label_dim
        for in_dim, out_dim, k in zip(input_dims[1:], output_dims[1:], keys[1:]):
            mlp = MLP([in_dim, out_dim], key=k, dropout=0.0)
            layer = DecoderLayer(func=split_and_reshape, mlp=mlp)
            self.layers.append(layer)

    def __call__(self, z, labels=None):
        def apply_layers(z_sample, label_sample=None):
            # Concatenate labels to latent vector
            if label_sample is not None:
                label_repeated = jnp.repeat(label_sample[None, :], z_sample.shape[0], axis=0)
                z_sample = jnp.concatenate([z_sample, label_repeated], axis=-1)
            
            # Process through layers
            for i,layer in enumerate(self.layers):
                z_sample = vmap(layer.mlp)(z_sample)
                z_sample = layer.func(z_sample)

            return z_sample

        # Apply the layers using vmap over the batch dimension
        return vmap(apply_layers)(z, labels)


class VariationalAutoencoder(eqx.Module):
    encoder: VAEEncoder
    decoder: VAEDecoder
    latent_dim: int

    def __init__(self, key, label_dim):
        dimensions = Settings.DIMENSIONS
        encoder_in_dims = dimensions["ENCODER_INPUT_DIMS"]
        encoder_out_dims = dimensions["ENCODER_OUTPUT_DIMS"]
        decoder_in_dims = dimensions["DECODER_INPUT_DIMS"]
        decoder_out_dims = dimensions["DECODER_OUTPUT_DIMS"]

        key1, key2 = random.split(key)
        self.encoder = VAEEncoder(
            input_dims=encoder_in_dims,
            output_dims=encoder_out_dims,
            key=key1,
            label_dim=label_dim,
        )
        self.decoder = VAEDecoder(
            input_dims=decoder_in_dims,
            output_dims=decoder_out_dims,
            key=key2,
            label_dim=label_dim
        )

        self.latent_dim = encoder_out_dims[-1]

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

    def __call__(self, x, labels):
        # Encode to latent space
        mean, logvar = self.encoder(x, labels)
        z = self.reparameterize(mean, logvar)

        # Decode from latent space
        decoded = self.decoder(z, labels)
        return decoded, mean, logvar
# %%
