#%%
import pyvista as pv

def visualize_obj(file_path):
    # Load the .obj file
    mesh = pv.read(file_path)
    
    # Initialize the plotter
    plotter = pv.Plotter()
    
    # Add the mesh to the plotter
    plotter.add_mesh(mesh, edge_color='blue', show_edges=True)
    
    # Show the plot
    plotter.show()

# Example testing
visualize_obj('Example_Model_Apple.obj')
# %%
