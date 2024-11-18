# %% Imports
import jax
import jax.numpy as jnp
from jax import grad, jit
import optax
import equinox as eqx
from jax import random, vmap
from functools import partial
import jax.tree_util as jtu
import dataclasses

from EquinoxAE import MLP, Autoencoder
# import importlib
# importlib.reload(Autoencoder)

from VisualizeOBJ import visualize_triangle_soup

class Generator(eqx.Module):
    mlp: MLP

    def __init__(self, latent_dim, output_dim, key):
        self.mlp = MLP([latent_dim, 2048, 4096, output_dim], key=key)

    def __call__(self, z):
        result = jnp.stack([self.mlp(sample) for sample in z])
        return result
    
class Discriminator(eqx.Module):
    mlp: MLP

    def __init__(self, input_dim, key):
        # Define the MLP with the appropriate input dimension
        self.mlp = MLP([input_dim, 2048, 256, 1], key=key)

    def __call__(self, x):
        # Reshape x to remove any extra dimensions if necessary
        if x.ndim == 3 and x.shape[1] == 1:
            x = x.reshape((x.shape[0], x.shape[2]))  # Reshape from (batch_size, 1, 8192) to (batch_size, 8192)
        
        # Apply MLP to each sample in the batch
        results = [self.mlp(sample) for sample in x]
        result = jnp.stack(results)
        
        # Apply sigmoid activation to each output for probability interpretation
        return jax.nn.sigmoid(result)

class GAN(eqx.Module):
    generator: Generator
    discriminator: Discriminator
    gen_optimizer: optax.GradientTransformation = eqx.field(static=True)
    disc_optimizer: optax.GradientTransformation = eqx.field(static=True)
    latent_dim: int = eqx.field(static=True)

    def __init__(self, latent_dim, output_dim, key):
        gen_key, disc_key = random.split(key)
        self.generator = Generator(latent_dim=latent_dim, output_dim=output_dim, key=gen_key)
        self.discriminator = Discriminator(input_dim=output_dim, key=disc_key)
        self.gen_optimizer = optax.adam(1e-5)
        self.disc_optimizer = optax.adam(1e-5)
        self.latent_dim = latent_dim

    def generator_loss(self, generator, discriminator, noise):
        fake_data = generator(noise)
        fake_output = discriminator(fake_data)
        return -jnp.mean(jnp.log(fake_output + 1e-8))

    def discriminator_loss(self, discriminator, generator, real_data, noise):
        
        fake_data = generator(noise)
        real_output = discriminator(real_data)
        fake_output = discriminator(fake_data)
        return -jnp.mean(jnp.log(real_output + 1e-8) + jnp.log(1 - fake_output + 1e-8))

    def train_step(self, real_data, key, gen_opt_state, disc_opt_state):
        # Sample noise for the generator
        key, subkey = random.split(key)
        noise = random.normal(subkey, (real_data.shape[0], self.latent_dim))

        # Compute generator gradients and loss
        gen_loss_value, gen_grads = eqx.filter_value_and_grad(self.generator_loss)(
            self.generator, self.discriminator, noise
        )

        # Compute discriminator gradients and loss
        disc_loss_value, disc_grads = eqx.filter_value_and_grad(self.discriminator_loss)(
            self.discriminator, self.generator, real_data, noise
        )

        # Update generator parameters
        gen_updates, gen_opt_state = self.gen_optimizer.update(
            gen_grads, gen_opt_state
        )
        generator = eqx.apply_updates(self.generator, gen_updates)

        # Update discriminator parameters
        disc_updates, disc_opt_state = self.disc_optimizer.update(
            disc_grads, disc_opt_state
        )
        discriminator = eqx.apply_updates(self.discriminator, disc_updates)

        return gen_loss_value, disc_loss_value, generator, discriminator, gen_opt_state, disc_opt_state


    def generate_samples(self, num_samples, key):
        noise = random.normal(key, (num_samples, self.latent_dim))
        return self.generator(noise)
    
