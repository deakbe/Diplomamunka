import open3d as o3d
import numpy as np

#pcd = o3d.io.read_point_cloud("input.ply")
pcd_data = o3d.data.PCDPointCloud()
pcd = o3d.io.read_point_cloud(pcd_data.path)

# Kezdő bounding box
center = np.array([0, 0, 0])
extent = np.array([1, 2, 1])
R = np.eye(3)

obb = o3d.geometry.OrientedBoundingBox(center, R, extent)
obb.color = (1, 0, 0)

step = 0.1

def update(vis):
    vis.update_geometry(obb)
    vis.update_geometry(pcd)
    vis.poll_events()
    vis.update_renderer()

def move_x_positive(vis):
    c = np.asarray(obb.center).copy()
    c[0] += step
    obb.center = c
    update(vis)
    return False

def move_x_negative(vis):
    c = np.asarray(obb.center).copy()
    c[0] -= step
    obb.center = c
    update(vis)
    return False

def move_y_positive(vis):
    c = np.asarray(obb.center).copy()
    c[1] += step
    obb.center = c
    update(vis)
    return False

def move_y_negative(vis):
    c = np.asarray(obb.center).copy()
    c[1] -= step
    obb.center = c
    update(vis)
    return False

def move_z_positive(vis):
    c = np.asarray(obb.center).copy()
    c[2] += step
    obb.center = c
    update(vis)
    return False

def move_z_negative(vis):
    c = np.asarray(obb.center).copy()
    c[2] -= step
    obb.center = c
    update(vis)
    return False

def shrink(vis):
    e = np.asarray(obb.extent).copy()
    e *= 0.9
    obb.extent = e
    update(vis)
    return False

def grow(vis):
    e = np.asarray(obb.extent).copy()
    e *= 1.1
    obb.extent = e
    update(vis)
    return False

def rotate_z(vis):
    R = obb.R.copy()
    R = R @ o3d.geometry.get_rotation_matrix_from_xyz((0, 0, np.pi/18))
    obb.R = R
    update(vis)
    return False

def crop_and_save(vis):
    cropped = pcd.crop(obb)
    o3d.io.write_point_cloud("cropped_dragbox.ply", cropped)
    #o3d.io.write_point_cloud("original.ply", pcd)
    print("Mentve: cropped_dragbox.ply")
    return False

key_to_callback = {}
key_to_callback[ord("W")] = move_x_positive
key_to_callback[ord("S")] = move_x_negative
key_to_callback[ord("A")] = move_y_positive
key_to_callback[ord("D")] = move_y_negative
key_to_callback[ord("F")] = move_z_positive
key_to_callback[ord("G")] = move_z_negative
key_to_callback[ord("N")] = shrink
key_to_callback[ord("K")] = grow
key_to_callback[ord("R")] = rotate_z
key_to_callback[ord("C")] = crop_and_save

o3d.visualization.draw_geometries_with_key_callbacks(
    [pcd, obb], key_to_callback
)