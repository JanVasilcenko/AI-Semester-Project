#%%
import numpy as np
import pyvista as pv
import os
import numpy as np
from postprocessing import triangle_soup_to_obj_trimesh


# %%
def visualize_triangle_soup(triangle_soup, filename, multiple_angles=False, save=False):
    # print("Showing: ", filename)
    triangles_flat = np.array(triangle_soup)
    triangles = triangles_flat.reshape(-1, 3, 3)
    triangle_soup_to_obj_trimesh(triangles, filename + '.obj')

    if multiple_angles:
        plot_with_preset_views("Models/TempModels/" + filename + ".obj")
    else:
        plot_obj_default("Models/TempModels/" + filename + ".obj")

    if save:
        save_or_plot([(pv.read("Models/TempModels/" + filename + ".obj"), "GIF/" + filename + "_" + ".obj")], show=False, save_directory="Models/TempModels/")

def plot_obj_default(file_path):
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
            # print(f"Saved {file_path}")


# %%
def plot_obj_default(file_path):
    # Load the .obj file
    mesh = pv.read(file_path)
    
    # Initialize the plotter
    plotter = pv.Plotter()
    
    # Add the mesh to the plotter
    plotter.add_mesh(mesh, edge_color='blue')
    
    # Show the plot
    plotter.show(cpos="zx")

 
 #%% 
def get_adjusted_camera_position(mesh):
    """Helper function to retrieve the adjusted camera position for a mesh."""
    plotter = pv.Plotter()
    plotter.add_mesh(mesh, color='white')
    plotter.view_isometric()
    adjusted_camera_position = plotter.camera_position
    return adjusted_camera_position

def plot_with_rotated_views(file_path, angles=[0, 45, 135, 180, 225, 280]):
    """
    Visualizes an .obj file in a 2x3 grid with different camera angles.
    
    Args:
        file_path (str): Path to the .obj file.

        angles (list): Preset of angles for camera rotation.
    """
    # Load the .obj file
    mesh = pv.read(file_path)
    
    # Get the adjusted camera position using a helper function
    original_position, focal_point, view_up = get_adjusted_camera_position(mesh)
    
    if(len(angles) != 6):
        raise ValueError(f"Number of angles should be equal to number of subplots: Got {len(angles)} and 6")

    # Function to rotate a camera position around the focal point
    def rotate_camera(pos, focal, angle_degrees):
        angle_radians = np.radians(angle_degrees)
        # Translate position to origin relative to focal point
        position = np.array(pos) - np.array(focal)
        
        # Rotation matrix around the Z-axis (could adjust for other axes)
        rotation_matrix = np.array([
            [np.cos(angle_radians), -np.sin(angle_radians), 0],
            [np.sin(angle_radians),  np.cos(angle_radians), 0],
            [0,                     0,                    1]
        ])
        
        # Rotate position and translate back
        rotated_position = np.dot(rotation_matrix, position) + focal
        return rotated_position.tolist()

    # Create the main plotter with a 2x3 grid layout for subplots
    plotter = pv.Plotter(shape=(2, 3), window_size=(1200, 800))

    # Loop over each subplot position and set a rotated camera angle
    for i in range(2):
        for j in range(3):
            # Activate the subplot at (i, j) position
            plotter.subplot(i, j)
            plotter.add_mesh(mesh, color='white', show_edges=True, edge_color='darkgreen')
            
            # Rotate the camera position by the specified angle
            angle = angles[i * 3 + j]
            rotated_position = rotate_camera(original_position, focal_point, angle)
            
            # Set the camera position with rotated view
            plotter.camera_position = [rotated_position, focal_point, view_up]
            
            # Optionally add a title to each subplot
            plotter.add_text(f"Rotation {angle}°", font_size=10, position="upper_edge")
    
    # Show the composite plot with all subplots
    plotter.show()


# Example usage
# plot_with_rotated_views('Example_Model_Apple.obj')

# %%
def plot_with_preset_views(file_path):
    # Load the .obj file
    mesh = pv.read(file_path)
    
    # Create a plotter object with a grid layout (2x3 grid)
    plotter = pv.Plotter(shape=(2, 3))  # 2 rows, 3 columns
    
    # Define the views and labels for each subplot
    views = [
        {"view": "xy", "label": "Front"},
        {"view": "xz", "label": "Bottom"},
        {"view": "yz", "label": "Side"},
        {"view": "isometric", "label": "Isometric"},
        {"view": "zx", "label": "Top"},
        {"view": "zy", "label": "Back"}
    ]
    
    # Loop through the views and create subplots
    for i, view in enumerate(views):
        row = i // 3
        col = i % 3
        
        # Add the mesh to the subplot
        plotter.subplot(row, col)
        plotter.add_mesh(mesh)
        
        # Add the label to the subplot
        plotter.add_text(view["label"], position='upper_edge', font_size=10)
        
        # Set the camera position based on the view
        if view["view"]:
            getattr(plotter, f"view_{view['view']}")()  # Use the predefined view method
    
    # Show the plot with all subplots
    plotter.show()

# Example usage
# plot_with_preset_views('preprocessed.obj')
# %%
