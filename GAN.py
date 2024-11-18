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
        self.mlp = MLP([latent_dim, 256, 512, output_dim], key=key)

    def __call__(self, z):
        result = jnp.stack([self.mlp(sample) for sample in z])
        return result
    
class Discriminator(eqx.Module):
    mlp: MLP

    def __init__(self, input_dim, key):
        # Define the MLP with the appropriate input dimension
        self.mlp = MLP([input_dim, 512, 256, 1], key=key)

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
        self.gen_optimizer = optax.adam(1e-4)
        self.disc_optimizer = optax.adam(1e-4)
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

        # Compute generator gradients
        gen_loss_value, gen_grads = eqx.filter_value_and_grad(self.generator_loss)(
            self.generator, self.discriminator, noise
        )
        gen_updates, gen_opt_state = self.gen_optimizer.update(
            gen_grads, gen_opt_state
        )
        generator = eqx.apply_updates(self.generator, gen_updates)

        # Compute discriminator gradients
        disc_loss_value, disc_grads = eqx.filter_value_and_grad(self.discriminator_loss)(
            self.discriminator, generator, real_data, noise
        )
        disc_updates, disc_opt_state = self.disc_optimizer.update(
            disc_grads, disc_opt_state
        )
        discriminator = eqx.apply_updates(self.discriminator, disc_updates)

        return gen_loss_value, disc_loss_value, generator, discriminator, gen_opt_state, disc_opt_state

    def generate_samples(self, num_samples, key):
        noise = random.normal(key, (num_samples, self.latent_dim))
        return self.generator(noise)
    

# %% Test
# Parameters
batch_size = 8         # Number of samples in a batch
num_groups = 128        # Number of groups (e.g., triangles in your data)
features = 9 # Dimension of features per group
label_dim = 4          # Number of classes (e.g., 'tree', 'gun', 'flower', 'chairs')

hidden_size_1 = 128
hidden_size_2 = 256
hidden_size_3 = 512
hidden_size_4 = 1024
hidden_size_5 = 2048
hidden_size_6 = 4096
hidden_size_7 = 8192

# maybe save them in Global thing too
dimension_dict = {
    "ENCODER_INPUT_DIMS": [features * 2, hidden_size_1 * 2, hidden_size_2 * 2, hidden_size_3 * 2, hidden_size_4 * 2, hidden_size_5 * 2, hidden_size_6 * 2],
    "ENCODER_OUTPUT_DIMS": [hidden_size_1, hidden_size_2, hidden_size_3, hidden_size_4, hidden_size_5, hidden_size_6, hidden_size_7],
    "DECODER_INPUT_DIMS": [hidden_size_7, hidden_size_6, hidden_size_5, hidden_size_4, hidden_size_3, hidden_size_2, hidden_size_1],
    "DECODER_OUTPUT_DIMS": [hidden_size_7, hidden_size_6, hidden_size_5, hidden_size_4, hidden_size_3, hidden_size_2, 18]
    }

# Parameters for testing
latent_dim = 128
output_dim = dimension_dict["DECODER_INPUT_DIMS"][0]
num_epochs = 1
batch_size = 8
label_dim = 4
key = random.PRNGKey(0)

# Initialize the GAN and autoencoder
key, gan_key, autoenc_key = random.split(key, 3)
gan = GAN(latent_dim=latent_dim, output_dim=output_dim+label_dim, key=gan_key)

# Assuming you have dimension_dict and label_dim defined as before
autoencoder = Autoencoder(dimensions=dimension_dict, key=autoenc_key, label_dim=label_dim)

# Create dummy data to simulate training
# For real data, you would use actual encoded samples from your dataset
x = random.normal(key, (batch_size, 128, 9))  # Replace with your actual input data
labels_one_hot = jax.nn.one_hot(random.randint(key, (batch_size,), 0, label_dim), label_dim)

# Encode the data to get real latent vectors for training the GAN
encoded_data = autoencoder.get_GAN_traindata(x, labels_one_hot)

gen_opt_state = gan.gen_optimizer.init(gan.generator)
disc_opt_state = gan.disc_optimizer.init(gan.discriminator)

for epoch in range(num_epochs):
    gen_loss, disc_loss, generator, discriminator, gen_opt_state, disc_opt_state = gan.train_step(
        real_data=encoded_data,
        key=key,
        gen_opt_state=gen_opt_state,
        disc_opt_state=disc_opt_state,
    )

    # Update the GAN module with new generator and discriminator
    gan = eqx.tree_at(
        lambda g: (g.generator, g.discriminator),
        gan,
        (generator, discriminator)
    )

    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Generator Loss: {gen_loss:.4f}, Discriminator Loss: {disc_loss:.4f}")

# Generate samples from the trained generator and decode them
generated_latent_space = gan.generate_samples(num_samples=batch_size, key=gan_key)

generated_latent_space = generated_latent_space.reshape(batch_size, 1, 8192+label_dim)
decoded_output = autoencoder.decoder(generated_latent_space)

# Evaluate the results (e.g., by checking shapes or displaying some information)
print("Generated decoded output shape:", decoded_output.shape)
# print("Sample output (first item):", decoded_output[0])

# %% visualize
for i in range(batch_size):
    visualize_triangle_soup(decoded_output[0], filename="whatever", multiple_angles=True)
# %%
