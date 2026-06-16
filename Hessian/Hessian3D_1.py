import numpy as np
import open3d as o3d
from scipy.ndimage import gaussian_filter
from scipy.spatial import KDTree


# =========================================================
# 1. VOXEL DENSITY FIELD
# =========================================================

def build_voxel_grid(points, voxel_size=0.02):

    min_p = np.min(points, axis=0)
    max_p = np.max(points, axis=0)

    dims = np.ceil((max_p - min_p) / voxel_size).astype(int) + 1

    grid = np.zeros(dims, dtype=np.float32)

    indices = ((points - min_p) / voxel_size).astype(int)

    for idx in indices:
        grid[tuple(idx)] += 1

    return grid, min_p, voxel_size


# =========================================================
# 2. 3D GAUSSIAN SMOOTHING (SCALE SPACE)
# =========================================================

def smooth_volume(grid, sigma=1.0):

    return gaussian_filter(grid, sigma=sigma)


# =========================================================
# 3. 3D FINITE DIFFERENCE HESSIAN
# =========================================================

def compute_hessian_3d(volume, i, j, k):

    def f(x, y, z):
        if (
            x < 1 or y < 1 or z < 1 or
            x >= volume.shape[0] - 1 or
            y >= volume.shape[1] - 1 or
            z >= volume.shape[2] - 1
        ):
            return 0.0
        return volume[x, y, z]

    # second derivatives
    f_xx = f(i+1,j,k) - 2*f(i,j,k) + f(i-1,j,k)
    f_yy = f(i,j+1,k) - 2*f(i,j,k) + f(i,j-1,k)
    f_zz = f(i,j,k+1) - 2*f(i,j,k) + f(i,j,k,k-1) if False else (
        f(i,j,k+1) - 2*f(i,j,k) + f(i,j,k-1)
    )

    # mixed derivatives
    f_xy = (f(i+1,j+1,k) - f(i+1,j-1,k) -
            f(i-1,j+1,k) + f(i-1,j-1,k)) / 4.0

    f_xz = (f(i+1,j,k+1) - f(i+1,j,k-1) -
            f(i-1,j,k+1) + f(i-1,j,k-1)) / 4.0

    f_yz = (f(i,j+1,k+1) - f(i,j+1,k-1) -
            f(i,j-1,k+1) + f(i,j-1,k-1)) / 4.0

    H = np.array([
        [f_xx, f_xy, f_xz],
        [f_xy, f_yy, f_yz],
        [f_xz, f_yz, f_zz]
    ])

    return H


# =========================================================
# 4. KEYPOINT DETECTION
# =========================================================

def detect_hessian_3d(pcd,
                       voxel_size=0.02,
                       sigma=1.0,
                       response_threshold=0.01):

    points = np.asarray(pcd.points)

    # -----------------------------
    # voxel grid
    # -----------------------------
    grid, origin, vs = build_voxel_grid(points, voxel_size)

    # -----------------------------
    # smoothing (scale space)
    # -----------------------------
    smoothed = smooth_volume(grid, sigma=sigma)

    keypoints = []

    # -----------------------------
    # Hessian computation
    # -----------------------------
    for i in range(1, smoothed.shape[0] - 1):
        for j in range(1, smoothed.shape[1] - 1):
            for k in range(1, smoothed.shape[2] - 1):

                H = compute_hessian_3d(smoothed, i, j, k)

                eigs = np.linalg.eigvals(H)

                response = np.abs(np.linalg.det(H))

                if response > response_threshold:

                    # voxel → world coord
                    x = origin[0] + i * vs
                    y = origin[1] + j * vs
                    z = origin[2] + k * vs

                    keypoints.append([x, y, z])

    return np.array(keypoints)


# =========================================================
# 5. VISUALIZATION
# =========================================================

def visualize(pcd, keypoints):

    pcd.paint_uniform_color([0.7, 0.7, 0.7])

    kp = o3d.geometry.PointCloud()
    kp.points = o3d.utility.Vector3dVector(keypoints)
    kp.paint_uniform_color([1, 0, 0])

    o3d.visualization.draw_geometries([pcd, kp])


# =========================================================
# MAIN
# =========================================================

def load_point_cloud():
    pcd_data = o3d.data.PCDPointCloud()
    A = o3d.io.read_point_cloud(pcd_data.path)
    return A

def adaptive_radius(pcd, num):
    distances = pcd.compute_nearest_neighbor_distance()
    resolution = np.mean(distances)

    radius = num * resolution

    return radius


if __name__ == "__main__":

    pcd = load_point_cloud()

    keypoints = detect_hessian_3d(
        pcd,
        voxel_size=0.03,   # 🔥 legfontosabb
        sigma=1.0,
        response_threshold=0.1
    )

    print("keypoints:", len(keypoints))

    visualize(pcd, keypoints)