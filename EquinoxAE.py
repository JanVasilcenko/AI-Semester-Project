# %% Imports
import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx
from jax import random, vmap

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
    activation: callable = eqx.static_field(default=jax.nn.tanh)

    def __init__(self, dims, key):
        """Initialize MLP layers."""
        keys = jax.random.split(key, len(dims) - 1)
        self.layers = [
            eqx.nn.Linear(in_dim, out_dim, key=k)
            for in_dim, out_dim, k in zip(dims[:-1], dims[1:], keys)
        ]

    def __call__(self, x):
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        x = self.layers[-1](x)  # No activation on the last layer
        return x

class EncoderLayer(eqx.Module):
    func: callable = eqx.static_field()
    mlp: MLP

    def __init__(self, func, mlp):
        self.func = func
        self.mlp = mlp

class Encoder(eqx.Module):
    layers: list  # List of EncoderLayer instances

    def __init__(self, input_dims, output_dims, key):
        keys = random.split(key, len(input_dims))
        self.layers = []
        for in_dim, out_dim, k in zip(input_dims, output_dims, keys):
            mlp = MLP([in_dim, out_dim], key=k)
            layer = EncoderLayer(func=greedy_grouping, mlp=mlp)
            self.layers.append(layer)

    def __call__(self, x):
        # x is of shape (batch_size, groups, features)
        def apply_layers(x_sample):
            # x_sample is of shape (groups, features)
            for layer in self.layers:
                debug("Before grouping: ",x_sample.shape)
                x_sample = layer.func(x_sample)  # Should output (groups', features')
                debug("After grouping: ",x_sample.shape)
                x_sample = vmap(layer.mlp)(x_sample)  # Apply MLP to each group
            return x_sample

        # Apply the layers using vmap over the batch dimension
        x = vmap(apply_layers)(x)
        debug("Encoder done")
        return x

class DecoderLayer(eqx.Module):
    func: callable = eqx.static_field()
    mlp: MLP

    def __init__(self, func, mlp):
        self.func = func
        self.mlp = mlp

class Decoder(eqx.Module):
    layers: list  # List of DecoderLayer instances

    def __init__(self, input_dims, output_dims, key):
        keys = random.split(key, len(input_dims))
        self.layers = []
        for in_dim, out_dim, k in zip(input_dims, output_dims, keys):
            mlp = MLP([in_dim, out_dim], key=k)
            layer = DecoderLayer(func=split_and_reshape, mlp=mlp)
            self.layers.append(layer)

    def __call__(self, x):

        debug("Decoder start")

        # x is of shape (batch_size, groups, features)
        def apply_layers(x_sample):
            # x_sample is of shape (groups, features)
            for layer in self.layers:
                x_sample = vmap(layer.mlp)(x_sample)  # Apply MLP to each group
                debug("Before splitting: ", x_sample.shape)
                x_sample = layer.func(x_sample)  # Should output (groups', features')
                debug("After splitting: ", x_sample.shape)
            return x_sample

        # Apply the layers using vmap over the batch dimension
        x = vmap(apply_layers)(x)
        debug("Decoder done")
        return x

class Autoencoder(eqx.Module):
    encoder: Encoder
    decoder: Decoder

    def __init__(self, encoder_in_dims, encoder_out_dims, decoder_in_dims, decoder_out_dims, key):
        key1, key2 = random.split(key)
        self.encoder = Encoder(
            input_dims=encoder_in_dims,
            output_dims=encoder_out_dims,
            key=key1
        )
        self.decoder = Decoder(
            input_dims=decoder_in_dims,
            output_dims=decoder_out_dims,
            key=key2
        )

    def __call__(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

