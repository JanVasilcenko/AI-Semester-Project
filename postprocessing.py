def triangle_soup_to_obj(triangles_flat, filename):
    """
    Converts a triangle soup into an OBJ file.

    Parameters:
    
triangles_flat: A NumPy array of shape (N, 9), where N is the number of triangles.
                    Each triangle is represented by 9 numbers (3 vertices * 3 coordinates).
filename: The name of the OBJ file to write to."""

    # Reshape the flat triangles into (N, 3, 3)
    triangles = triangles_flat.reshape(-1, 3, 3)

    vertex_to_index = {}
    vertices = []
    index = 1
    print("TEST")
    # Collect unique vertices and assign indices
    for triangle in triangles:
        for vertex in triangle:
            vertex_tuple = tuple(vertex)
            if vertex_tuple not in vertex_to_index:
                vertex_to_index[vertex_tuple] = index
                vertices.append(vertex_tuple)
                index += 1

    with open(filename, 'w') as f:
        # Write vertex positions
        for vertex in vertices:
            f.write('v {} {} {}\n'.format(vertex))

        # Write faces using the vertex indices
        for triangle in triangles:
            indices = [vertex_to_index[tuple(vertex)] for vertex in triangle]
            f.write('f {} {} {}\n'.format(indices))