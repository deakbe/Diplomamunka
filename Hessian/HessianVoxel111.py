import numpy as np
import open3d as o3d
from scipy.spatial import KDTree
from numpy.linalg import eigvals

# =========================================================
# Pontfelhő normalizálás
# =========================================================

def normalize_point_cloud(points):
    center = np.mean(points, axis=0)
    points = points - center

    scale = np.max(np.linalg.norm(points, axis=1))

    points = points / scale

    return points

# =========================================================
# 1. VOXEL GRID DOWNSAMPLING
# =========================================================

def voxel_downsample(points, voxel_size=0.02):

    voxel_dict = {}

    for p in points:

        key = tuple((p / voxel_size).astype(np.int32))

        if key not in voxel_dict:
            voxel_dict[key] = []

        voxel_dict[key].append(p)

    voxels = []
    voxel_centers = []

    for k, pts in voxel_dict.items():

        pts = np.array(pts)

        center = np.mean(pts, axis=0)

        voxel_centers.append(center)
        voxels.append(pts)

    return np.array(voxel_centers)


# =========================================================
# 2. KVADRATIKUS FELÜLET
# =========================================================

def fit_quadratic_surface(points):

    X = points[:, 0]
    Y = points[:, 1]
    Z = points[:, 2]

    A = np.column_stack([
        X**2,
        Y**2,
        X * Y,
        X,
        Y,
        np.ones(len(points))
    ])

    coeffs, _, _, _ = np.linalg.lstsq(A, Z, rcond=None)
    return coeffs


# =========================================================
# 3. HESSIAN
# =========================================================

def compute_hessian(coeffs):

    a, b, c, d, e, f = coeffs

    return np.array([
        [2 * a, c],
        [c, 2 * b]
    ])


# =========================================================
# 4. NMS
# =========================================================

def nms(points, responses, radius):

    tree = KDTree(points)
    keep = []

    for i, p in enumerate(points):

        idx = tree.query_ball_point(p, radius)

        if responses[i] >= np.max(responses[idx]):
            keep.append(i)

    return points[keep], responses[keep]


# =========================================================
# 5. THRESHOLD
# =========================================================

def compute_threshold(responses, method="percentile", percentile=95, k=2.5):

    if method == "percentile":
        return np.percentile(responses, percentile)

    return np.mean(responses) + k * np.std(responses)


# =========================================================
# 6. DETEKTOR (VOXEL ALAPON)
# =========================================================

def detect_keypoints_voxel(pcd,
                           voxel_size=0.02,
                           radius=0.03,
                           min_neighbors=20,
                           eigen_ratio_threshold=6.0,
                           nms_radius=0.04,
                           threshold_method="percentile"):

    points = np.asarray(pcd.points)

    # -----------------------------------------------------
    # 5. Pontfelhő normalizálása
    # -----------------------------------------------------

    #points = normalize_point_cloud(points)

    # =====================================================
    # VOXELIZÁLÁS
    # =====================================================

    points = voxel_downsample(points, voxel_size)

    print("Voxel points:", len(points))

    tree = KDTree(points)

    candidates = []
    responses = []

    # =====================================================
    # DETEKTÁLÁS
    # =====================================================

    for i, p in enumerate(points):

        idx = tree.query_ball_point(p, radius)

        if len(idx) < min_neighbors:
            continue

        neigh = points[idx]
        centered = neigh - p

        cov = np.cov(centered.T)
        eigvals_cov, eigvecs = np.linalg.eigh(cov)

        normal = eigvecs[:, 0]
        t1 = eigvecs[:, 1]
        t2 = eigvecs[:, 2]

        local = []

        for q in centered:
            local.append([
                np.dot(q, t1),
                np.dot(q, t2),
                np.dot(q, normal)
            ])

        local = np.array(local)

        coeffs = fit_quadratic_surface(local)
        H = compute_hessian(coeffs)

        eigs = np.sort(np.abs(eigvals(H)))

        if eigs[0] < 1e-9:
            continue

        ratio = eigs[1] / eigs[0]

        if ratio > eigen_ratio_threshold:
            continue

        response = abs(np.linalg.det(H))

        candidates.append(p)
        responses.append(response)

    candidates = np.array(candidates)
    responses = np.array(responses)

    print("Before threshold:", len(candidates))

    # =====================================================
    # THRESHOLD
    # =====================================================

    threshold = compute_threshold(
        responses,
        method=threshold_method,
        percentile=95,
        k=2.5
    )

    print("Threshold:", threshold)

    mask = responses >= threshold

    candidates = candidates[mask]
    responses = responses[mask]

    print("After threshold:", len(candidates))

    # =====================================================
    # NMS
    # =====================================================

    keypoints, _ = nms(
        candidates,
        responses,
        nms_radius
    )

    print("Final keypoints:", len(keypoints))

    return keypoints


# =========================================================
# 7. VIZ
# =========================================================

def visualize(pcd, keypoints):

    pcd.paint_uniform_color([0.7, 0.7, 0.7])

    kp = o3d.geometry.PointCloud()
    kp.points = o3d.utility.Vector3dVector(keypoints)
    kp.paint_uniform_color([1, 0, 0])

    o3d.visualization.draw_geometries([pcd, kp])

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
    radius = adaptive_radius(pcd, 4)
    keypoints = detect_keypoints_voxel(
        pcd,
        voxel_size=0.02,          # 🔥 legfontosabb paraméter
        radius=radius,
        min_neighbors=6,
        eigen_ratio_threshold=6.0,
        nms_radius=0.05,
        threshold_method="percentile"
    )

    #visualize(pcd, keypoints)
    visualize_keypoints(pcd, keypoints)