import numpy as np
import open3d as o3d

import Helper
from Factory.Hessian.HessianNormalized import HessianNormalized
from Factory.Hessian.HessianVoxel import HessianVoxel

def visualize_keypoints(point_cloud,
                        keypoints):

    # Eredeti pontfelhő
    pcd = point_cloud

    pcd.paint_uniform_color([0.7, 0.7, 0.7])

    # Keypoint cloud
    key_pcd = o3d.geometry.PointCloud()

    key_pcd.points = o3d.utility.Vector3dVector(keypoints)

    key_pcd.paint_uniform_color([1, 0, 0])

    vis = o3d.visualization.Visualizer()

    vis.create_window()

    vis.add_geometry(pcd)
    vis.add_geometry(key_pcd)

    opt = vis.get_render_option()

    opt.point_size = 6.0

    vis.run()

    vis.destroy_window()

def load_point_cloud():
    pcd_data = o3d.data.PCDPointCloud()
    A = o3d.io.read_point_cloud(pcd_data.path)
    return A

if __name__ == "__main__":

    pcd = load_point_cloud()

    print(pcd)

    hessian = HessianVoxel(pcd)
    #hessian = HessianNormalized(pcd)
    keypoints = hessian.detect_hessian_keypoints()

    print(f"{len(pcd.points)} points detected")
    print(f"{len(keypoints)} keypoints detected")

    visualize_keypoints(pcd, keypoints)