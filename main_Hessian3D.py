import open3d as o3d
from Factory.Hessian3D.Hessian3D import Hessian3D

# =========================================================
# 6. VISUALIZATION
# =========================================================

def visualize(pcd, keypoints):

    pcd.paint_uniform_color([0.7, 0.7, 0.7])

    if len(keypoints) == 0:
        o3d.visualization.draw_geometries([pcd])
        return

    kp = o3d.geometry.PointCloud()
    kp.points = o3d.utility.Vector3dVector(keypoints)
    kp.paint_uniform_color([1, 0, 0])

    o3d.visualization.draw_geometries([pcd, kp])


def load_point_cloud():
    pcd_data = o3d.data.PCDPointCloud()
    return o3d.io.read_point_cloud(pcd_data.path)


if __name__ == "__main__":

    pcd = load_point_cloud()

    hessian = Hessian3D(pcd)

    keypoints, responses = hessian.detect_hessian_3d()

    print("before NMS:", len(keypoints))

    keypoints = hessian.voxel_nms(
        keypoints,
        responses   # 🔥 NMS control paraméter
    )

    print("after NMS:", len(keypoints))

    visualize(pcd, keypoints)