import numpy as np
import open3d as o3d
from scipy.spatial import KDTree
from numpy.linalg import eigvals


# =========================================================
# 1. NORMALIZÁLÁS
# =========================================================

def normalize_point_cloud(points):
    center = np.mean(points, axis=0)
    points = points - center

    scale = np.max(np.linalg.norm(points, axis=1))
    points = points / scale

    return points


# =========================================================
# 2. KVADRATIKUS FELÜLET ILLESZTÉS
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

    H = np.array([
        [2 * a, c],
        [c, 2 * b]
    ])

    return H


# =========================================================
# 4. NON-MAX SUPPRESSION
# =========================================================

def nms(points, responses, radius):

    tree = KDTree(points)
    keep = []

    for i, p in enumerate(points):

        idx = tree.query_ball_point(p, radius)
        local = responses[idx]

        if responses[i] >= np.max(local):
            keep.append(i)

    return points[keep], responses[keep]


# =========================================================
# 5. THRESHOLD STRATÉGIÁK
# =========================================================

def threshold_percentile(responses, percentile=95):
    """
    Csak a legfelső X%-ot tartjuk meg.
    Stabil, skála-invariáns.
    """

    T = np.percentile(responses, percentile)
    return T


def threshold_mean_std(responses, k=2.5):
    """
    T = μ + kσ
    Klasszikus statisztikai küszöb.
    Zajos adatoknál robusztus.
    """

    mu = np.mean(responses)
    sigma = np.std(responses)

    T = mu + k * sigma
    return T


def compute_threshold(responses,
                      method="percentile",
                      percentile=95,
                      k=2.5):

    if method == "percentile":
        return threshold_percentile(responses, percentile)

    elif method == "mean_std":
        return threshold_mean_std(responses, k)

    else:
        raise ValueError("Unknown method")


# =========================================================
# 6. DETEKTOR
# =========================================================

def detect_keypoints(pcd,
                     radius=0.03,
                     min_neighbors=25,
                     eigen_ratio_threshold=6.0,
                     nms_radius=0.04):

    points = np.asarray(pcd.points)
    points = normalize_point_cloud(points)

    tree = KDTree(points)

    all_candidates = []
    all_responses = []

    for i, p in enumerate(points):

        idx = tree.query_ball_point(p, radius)

        if len(idx) < min_neighbors:
            continue

        neighbors = points[idx]
        centered = neighbors - p

        cov = np.cov(centered.T)
        eigvals_cov, eigvecs = np.linalg.eigh(cov)

        normal = eigvecs[:, 0]
        t1 = eigvecs[:, 1]
        t2 = eigvecs[:, 2]

        local = []

        for q in centered:
            x = np.dot(q, t1)
            y = np.dot(q, t2)
            z = np.dot(q, normal)
            local.append([x, y, z])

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

        all_candidates.append(p)
        all_responses.append(response)

    all_candidates = np.array(all_candidates)
    all_responses = np.array(all_responses)

    print("Candidates before threshold:", len(all_candidates))

    # =====================================================
    # THRESHOLD VÁLASZTÁS (ITT KOMMENTELED BE AMELYIK KELL)
    # =====================================================

    THRESHOLD_METHOD = "percentile"
    # THRESHOLD_METHOD = "mean_std"

    if THRESHOLD_METHOD == "percentile":

        threshold = compute_threshold(
            all_responses,
            method="percentile",
            percentile=95
        )

    else:

        threshold = compute_threshold(
            all_responses,
            method="mean_std",
            k=2.5
        )

    print("Threshold:", threshold)

    mask = all_responses >= threshold

    candidates = all_candidates[mask]
    responses = all_responses[mask]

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
# 7. VIZUALIZÁCIÓ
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
    radius = adaptive_radius(pcd, 4)
    keypoints = detect_keypoints(pcd, radius, eigen_ratio_threshold=6.0, nms_radius=0.04, min_neighbors=5)

    visualize(pcd, keypoints)