# %%
from EquinoxAE import Autoencoder, Config, eqx
from VAE import VariationalAutoencoder
from Utils import save_model, load_model, load_model_compatible
from Settings import Settings
from jax import random
from jax import numpy as jnp

# %%
def save_model_with_config(model, path):
    """Save the Autoencoder model and its Config separately."""
    config_path = f"{path}_config.eqx"
    model_path = f"{path}_model.eqx"
    
    # Save model and config
    eqx.tree_serialise_leaves(config_path, model.config)
    eqx.tree_serialise_leaves(model_path, model)
    print(f"Model saved to {model_path}, Config saved to {config_path}.")

def load_model_with_config(path, VAE=False):
    """Load an Autoencoder model using its saved Config."""
    config_path = f"{path}_config.eqx"
    model_path = f"{path}_model.eqx"

    # Load the saved Config first
    saved_config = eqx.tree_deserialise_leaves(config_path, Config.default())
    print("Got Config!")
    print("Config dimensions from file:", saved_config.dimensions)
    print("Config target triangles from file:", saved_config.target_triangles)
    print("Config learning rate from file:", saved_config.learning_rate)

    # Create a shell model with the loaded Config
    key = random.PRNGKey(0)  # Dummy key
    if VAE:
        shell_model = VariationalAutoencoder(key=key, label_dim=Settings.LABEL_DIM, config=saved_config)
    else:
        shell_model = Autoencoder(key=key, label_dim=Settings.LABEL_DIM, config=saved_config)


    # Deserialize the model
    loaded_model = eqx.tree_deserialise_leaves(model_path, shell_model)
    print(f"Model '{path}' loaded successfully with its saved Config.")
    return loaded_model
# %%
# Create a model
key = random.PRNGKey(0)
config = Config.default()
model = Autoencoder(key=key, label_dim=Settings.LABEL_DIM, config=config)
print(model.config.dimensions)

# Save the model and config
save_model_with_config(model, "AE_test")

#%%
# Create a shell model for deserialization
loaded_model = load_model_with_config("AE_TEST")

# Verify hyperparameters match the saved settings, not the new defaults
print(f"Learning rate: {loaded_model.config.learning_rate}")
print(f"Target Triangles: {loaded_model.config.target_triangles}")
print(f"Layer Dimensions: {loaded_model.config.dimensions}")

# %%
key = random.PRNGKey(0)
config = Config.default()
model = Autoencoder(key=key, label_dim=Settings.LABEL_DIM, config=config)
save_model(model, "MEMB")
# %%
model = load_model_compatible("MEMB.eqx", VAE=False)
# %%
class AutoencoderWithConfig(eqx.Module):
    model: Autoencoder
    config: Config

    def __init__(self, model: Autoencoder, config: Config):
        self.model = model
        self.config = config

def save_model_with_config(path: str, model: Autoencoder, config: Config):
    model_with_config = AutoencoderWithConfig(model=model, config=config)
    with open(path, 'wb') as f:
        # Serialize both the model and config
        eqx.tree_serialize(model_with_config, f)
    

# %%
config = Config.default()
model = Autoencoder(key=random.PRNGKey(0), label_dim=Settings.LABEL_DIM, config=config)
# Save both model and config to a single file
save_model_with_config('model_with_config', model, config)
# %%
