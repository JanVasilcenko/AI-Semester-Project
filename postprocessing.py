#%% run
import trimesh
import numpy as np

def triangle_soup_to_obj_trimesh(triangles, filename):
    vertices, faces = triangles_to_vertices_faces(triangles)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    mesh.export("Models/TempModels/" + filename)

def triangles_to_vertices_faces(triangles):
    all_vertices = triangles.reshape(-1, 3)
    vertices, indices = np.unique(all_vertices, axis=0, return_inverse=True)
    faces = indices.reshape(-1, 3)
    return vertices, faces

# %%
