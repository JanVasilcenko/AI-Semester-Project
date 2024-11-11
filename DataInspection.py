#%% inspection
import time
import numpy as np
import jax.numpy as jnp
import os

from preprocessing import load_processed_data
from postprocessing import triangle_soup_to_obj
from VisualizeOBJ import visualize_obj

output_folder = 'Models\PreprocessedTreeModels'
processed_data = load_processed_data(output_folder, target_triangles=64)

processed_data_jax = jnp.array(processed_data)
directory = output_folder

for i,filename in enumerate(os.listdir(directory)):

    triangles_flat = np.array(processed_data_jax[i])
    triangles = triangles_flat.reshape(-1, 3, 3)
    triangle_soup_to_obj_trimesh(triangles, 'preprocessed.obj')

    visualize_obj("preprocessed.obj")

    f = os.path.join(directory, filename)
    if os.path.isfile(f):
        print("Name: ", filename)
    time.sleep(2)