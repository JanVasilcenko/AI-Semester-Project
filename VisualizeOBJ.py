#%%
import numpy as np
import pyvista as pv
import os
from postprocessing import triangle_soup_to_obj_trimesh

# %%
def visualize_triangle_soup(triangle_soup, filename):
    print("Showing: ", filename)
    triangles_flat = np.array(triangle_soup)
    triangles = triangles_flat.reshape(-1, 3, 3)
    triangle_soup_to_obj_trimesh(triangles, filename + '.obj')

    visualize_obj("Models/TempModels/" + filename + ".obj")

def visualize_obj(file_path):
    # Load the .obj file
    mesh = pv.read(file_path)
    
    # Initialize the plotter
    plotter = pv.Plotter()
    
    # Add the mesh to the plotter
    plotter.add_mesh(mesh, edge_color='blue', show_edges=True)
    
    # Show the plot
    plotter.show()

# %%
def load_models(input_data):
    """
    Loads .obj files from a directory or list.
    Returns a list of pyvista meshes.
    """
    meshes = []

    if isinstance(input_data, str) and os.path.isdir(input_data):
        # Load all .obj files in the directory
        for file_name in os.listdir(input_data):
            if file_name.endswith('.obj'):
                file_path = os.path.join(input_data, file_name)
                mesh = pv.read(file_path)
                meshes.append((mesh, file_name))
    elif isinstance(input_data, list):
        # Load each item in the list; it can be either a path or a mesh
        for item in input_data:
            if isinstance(item, str) and item.endswith('.obj'):
                mesh = pv.read(item)
                meshes.append((mesh, os.path.basename(item)))
            elif isinstance(item, pv.PolyData):
                # Already loaded mesh
                meshes.append((item, "custom_mesh.obj"))
    else:
        raise ValueError("Input data must be a valid directory path or a list of file paths or mesh objects.")
    
    return meshes

def save_or_plot(meshes, show=True, save_directory=None):
    """
    Visualizes or saves multiple .obj files as images.
    
    Args:
        meshes (list): List of tuples containing pyvista meshes and their names.
        show (bool): If True, displays the meshes interactively. If False, saves images.
        save_directory (str): Directory path to save images if show is False.
    
    Raises:
        ValueError: If show is False and save_directory is None.
    """
    # Check if save_directory is provided when show=False
    if not show and save_directory is None:
        raise ValueError("Please provide a save_directory if show is set to False.")
    
    plotter = pv.Plotter(off_screen=not show)  # Use off_screen for saving

    for mesh, name in meshes:
        plotter.clear()  # Clear previous plot
        plotter.add_mesh(mesh, show_edges=True)
        
        if show:
            plotter.show()
        else:
            # Ensure save_directory exists
            if not os.path.exists(save_directory):
                os.makedirs(save_directory)
            file_path = os.path.join(save_directory, f"{os.path.splitext(name)[0]}.png")
            plotter.screenshot(file_path)
            print(f"Saved {file_path}")
 