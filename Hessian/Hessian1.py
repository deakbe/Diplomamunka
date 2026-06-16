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
# Lokális kvadratikus felület illesztés
# z = ax² + by² + cxy + dx + ey + f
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
# Hessian mátrix
# =========================================================

def compute_hessian(coeffs):

    a, b, c, d, e, f = coeffs

    H = np.array([
        [2 * a, c],
        [c, 2 * b]
    ])

    return H


# =========================================================
# Non Maximum Suppression
# =========================================================

def non_maximum_suppression(points,
                            responses,
                            radius):

    tree = KDTree(points)

    keep = []

    for i, p in enumerate(points):

        idx = tree.query_ball_point(p, radius)

        local_responses = responses[idx]

        if responses[i] >= np.max(local_responses):
            keep.append(i)

    return points[keep], responses[keep]


# =========================================================
# Hessian Keypoint Detector
# =========================================================

def detect_hessian_keypoints(
        point_cloud,
        radius=0.03,
        min_neighbors=20,
        response_threshold=0.01,
        eigen_ratio_threshold=4.0,
        nms_radius=0.05):

    points = np.asarray(point_cloud.points)

    # -----------------------------------------------------
    # 5. Pontfelhő normalizálása
    # -----------------------------------------------------

    points = normalize_point_cloud(points)

    tree = KDTree(points)

    candidate_points = []
    responses = []

    for i, p in enumerate(points):

        # -------------------------------------------------
        # Neighborhood
        # -------------------------------------------------

        idx = tree.query_ball_point(p, radius)

        if len(idx) < min_neighbors:
            continue

        neighbors = points[idx]

        centered = neighbors - p

        # -------------------------------------------------
        # PCA lokális koordinátarendszer
        # -------------------------------------------------

        cov = np.cov(centered.T)

        eigvals_cov, eigvecs = np.linalg.eigh(cov)

        normal = eigvecs[:, 0]

        t1 = eigvecs[:, 1]
        t2 = eigvecs[:, 2]

        local_points = []

        for q in centered:

            x = np.dot(q, t1)
            y = np.dot(q, t2)
            z = np.dot(q, normal)

            local_points.append([x, y, z])

        local_points = np.array(local_points)

        # -------------------------------------------------
        # Kvadratikus felület illesztés
        # -------------------------------------------------

        coeffs = fit_quadratic_surface(local_points)

        # -------------------------------------------------
        # Hessian
        # -------------------------------------------------

        H = compute_hessian(coeffs)

        eigs = np.abs(eigvals(H))

        eigs = np.sort(eigs)

        lambda_min = eigs[0]
        lambda_max = eigs[1]

        # -------------------------------------------------
        # 4. Eigenvalue ratio
        # -------------------------------------------------

        if lambda_min < 1e-9:
            continue

        ratio = lambda_max / lambda_min

        if ratio > eigen_ratio_threshold:
            continue

        # -------------------------------------------------
        # 1. Hessian determinant response
        # -------------------------------------------------

        response = abs(np.linalg.det(H))

        # -------------------------------------------------
        # Threshold
        # -------------------------------------------------

        if response > response_threshold:

            candidate_points.append(p)
            responses.append(response)

    candidate_points = np.array(candidate_points)
    responses = np.array(responses)

    print(f"Candidates before NMS: {len(candidate_points)}")

    # -----------------------------------------------------
    # 3. Non-Maximum Suppression
    # -----------------------------------------------------

    keypoints, final_responses = non_maximum_suppression(
        candidate_points,
        responses,
        nms_radius
    )

    print(f"Final keypoints after NMS: {len(keypoints)}")

    return keypoints


# =========================================================
# Vizualizáció
# =========================================================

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

    # -----------------------------------------------------
    # Betöltés
    # -----------------------------------------------------

    pcd = load_point_cloud()

    print(pcd)

    # -----------------------------------------------------
    # Keypoint detection
    # -----------------------------------------------------

    radius = adaptive_radius(pcd, 4)
    keypoints = detect_hessian_keypoints(
        pcd,

        # neighborhood radius
        radius=radius,

        # minimum neighbors
        min_neighbors=6,

        # determinant threshold
        response_threshold=0.001,

        # eigenvalue ratio
        eigen_ratio_threshold=6.0,

        # NMS radius
        nms_radius=0.04
    )

    print(f"{len(pcd.points)} points detected")
    print(f"{len(keypoints)} keypoints detected")

    # -----------------------------------------------------
    # Vizualizáció
    # -----------------------------------------------------

    visualize_keypoints(pcd, keypoints)