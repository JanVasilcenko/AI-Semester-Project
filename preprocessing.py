# %% Imports
import pyassimp
import jax.numpy as jnp
import os
from tqdm import tqdm
import trimesh
import pickle
import numpy as np

#%% Variables definition
target_triangle_count = 64
bins = 256

TEST = False

#%% Preprocess data by loading them simplifying or subdividing models to have 100 triangles
def load_processed_data(output_folder="Models\Data", target_triangles=128, input_filter=[]):
    """Load all processed .pkl files and combine into an array of shape (num_files, target_triangles, 9)."""
    all_data = []
    labels = []
    # Loop through each file in the output folder
    for filename in os.listdir(output_folder):
        if filename.endswith('.pkl'):
            file_path = os.path.join(output_folder, filename)
            
            try:
                label = int(filename.split('_')[0])
            except ValueError:
                print(f"Skipping {filename}: unable to extract label")
                continue

            if input_filter and label not in input_filter:
                continue
            # Load the file
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
                
                # Ensure data is in the expected shape (100, 9)
                if data.shape == (target_triangles, 9):
                    all_data.append(data)
                    labels.append(label)
                else:
                    print(f"Skipping {filename}: unexpected shape {data.shape}")
    
    # Convert list to a NumPy array with shape (num_files, 100, 9)
    combined_data = np.array(all_data)
    print(f"Combined data shape: {combined_data.shape}")
    return combined_data, labels

def load_and_process_fbx(file_path, target_triangles=100, num_bins=256, show_details=False):
    """Load a model, adjust triangle count, normalize vertices, discretize coordinates, and save as triangle soup."""
    with pyassimp.load(file_path) as scene:
        # Extract vertices and faces
        triangle_soup = []
        for mesh in scene.meshes:
            for face in mesh.faces:
                if len(face) == 3:  # Only triangles
                    triangle = [mesh.vertices[face[0]], mesh.vertices[face[1]], mesh.vertices[face[2]]]
                    triangle_soup.append(triangle)

        # Convert triangle soup to vertices and faces for trimesh processing
        vertices = [vertex for triangle in triangle_soup for vertex in triangle]
        vertices = np.array(vertices)
        faces = np.arange(len(vertices)).reshape(-1, 3)

        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)

        print(f"Initial number of triangles: {len(triangle_soup)}")
        print(f"Initial number of faces: {len(mesh.faces)}")

        # Convert triangle soup to shape (100, 9)
        triangle_data = [mesh.vertices[face[i]] for face in mesh.faces for i in range(3)]
        triangle_soup_array = np.array(triangle_data).reshape(target_triangles, 9)

        # Normalize to [-1, 1] range
        min_val, max_val = triangle_soup_array.min(), triangle_soup_array.max()
        normalized_triangles = 2 * (triangle_soup_array - min_val) / (max_val - min_val) - 1

    return np.array(normalized_triangles)

def process_folder(input_folder, output_folder, label : int, target_triangles=100, num_bins=256, show_details=False):
    print("Preprocessing models:", input_folder)
    for filename in tqdm(os.listdir(input_folder)):
        if filename.lower().endswith('.fbx'):
            file_path = os.path.join(input_folder, filename)
            
            if show_details:
                print(f"\nProcessing {filename}...")
            
            # Process the FBX file
            binned_soup = load_and_process_fbx(file_path, target_triangles, num_bins, show_details=show_details)
            if binned_soup is None:
                continue  # Skip saving if the model couldn't be processed
            
            # Save the binned triangle soup as a pickle file
            output_path = os.path.join(output_folder, str(label) + "_" + f"{os.path.splitext(filename)[0]}.pkl")
            
            with open(output_path, 'wb') as f:
                pickle.dump(binned_soup, f)
            
            if show_details:
                print(f"Saved binned triangle soup to {output_path}")

def load_all(target_triangle_count):
    parent_path = "Models\Categories"
    output_folder = "Models\Data"
    label_dict = {}
    current_label = 0

    for category_name in os.listdir(parent_path):
        category_dict = os.path.join(parent_path, category_name)
        assert os.path.isdir(category_dict), "Invalid folder. Directory: " + category_dict + " doesnt exit"
        
        if not category_name in label_dict:
            label_dict[category_name] = current_label

        process_folder(input_folder=category_dict, output_folder=output_folder, target_triangles=target_triangle_count, label=current_label)
        current_label += 1
    
    with open("LABEL-DICT.pkl", 'wb') as f:
        pickle.dump(label_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    return label_dict

def load_label_dict(target_triangle_count):
    dict_file_name = "LABEL-DICT.pkl"
    if os.path.isfile(dict_file_name):
        with open(dict_file_name) as f:
            return pickle.load(f)
        
    else:
        return load_all(target_triangle_count)

def test():
    load_all(128)

if TEST:
    test()
# %%
