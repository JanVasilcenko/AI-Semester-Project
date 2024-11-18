import equinox as eqx
from jax import random, nn
from jax import numpy as jnp
from Settings import Settings

from EquinoxAE import Autoencoder

def save_model(model, path):
    """Save an Equinox model to a specified path."""
    eqx.tree_serialise_leaves(path, model)

def load_model(path, dimensions : dict):
    """Load an Equinox model from a specified path.
    
    Args:
        path: Path to the saved model file.
        encoder_in_dims: List of input dimensions for the encoder layers.
        encoder_out_dims: List of output dimensions for the encoder layers.
        decoder_in_dims: List of input dimensions for the decoder layers.
        decoder_out_dims: List of output dimensions for the decoder layers.
        key: PRNG key for initializing model parameters.
    
    Returns:
        Loaded Autoencoder model.
    """

    # key doesnt matter since we set parameters anyway
    key = random.PRNGKey(0)

    # Create a fresh model to load into, with the same structure as the saved model
    model = Autoencoder(
        encoder_in_dims=dimensions["ENCODER_INPUT_DIMS"], 
        encoder_out_dims=dimensions["ENCODER_OUTPUT_DIMS"],
        decoder_in_dims=dimensions["DECODER_INPUT_DIMS"],
        decoder_out_dims=dimensions["DECODER_OUTPUT_DIMS"],
        key=key)
    
    # Load model parameters from file
    model = eqx.tree_deserialise_leaves(path, model)
    return model

def one_hot(labels):
    labels = nn.one_hot(jnp.array(labels), len(Settings.LABEL_DICT))