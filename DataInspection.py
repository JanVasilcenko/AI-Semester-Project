#%% inspection
import time
import numpy as np
import jax.numpy as jnp
import os

from preprocessing import load_processed_data
from VisualizeOBJ import visualize_triangle_soup

output_folder = 'C:/Users/Toom/Documents/AI/AI-Semester-Project/Models/Data'

processed_data_jax, _ = load_processed_data(input_filter=[1])
directory = output_folder

for i,filename in enumerate(os.listdir(directory)):
    
    triangles_flat = np.array(processed_data_jax[i])
    triangles = triangles_flat.reshape(-1, 3, 3)
    visualize_triangle_soup(triangles, 'preprocessed.obj')

    f = os.path.join(directory, filename)
    if os.path.isfile(f):
        print("Name: ", filename)
    time.sleep(2)
# %%
