import open3d as o3d
import numpy as np
import copy

def compute_covariance(neighbors):
    centroid = np.mean(neighbors, axis=0)
    cov = np.zeros((3, 3))
    for p in neighbors:
        diff = p - centroid
        cov += np.outer(diff, diff)
    return cov / len(neighbors)


def iss_keypoints(pcd, radius=0.05, gamma21=0.8, gamma32=0.8):
    points = np.asarray(pcd.points)
    tree = o3d.geometry.KDTreeFlann(pcd)

    keypoints = []

    for i, p in enumerate(points):
        [k, idx, _] = tree.search_radius_vector_3d(p, radius)
        if k < 5:
            continue

        neighbors = points[idx]
        cov = compute_covariance(neighbors)
        eigvals, _ = np.linalg.eig(cov)
        eigvals = np.sort(eigvals)[::-1]

        if eigvals[0] == 0 or eigvals[1] == 0:
            continue

        if (eigvals[1]/eigvals[0] < gamma21) and (eigvals[2]/eigvals[1] < gamma32):
            keypoints.append(i)

    return keypoints

def iss_builtin(pcd):
    keypoints = o3d.geometry.keypoint.compute_iss_keypoints(
        pcd,
        salient_radius=0.05,
        non_max_radius=0.05,
        gamma_21=0.975,
        gamma_32=0.975
    )
    return np.asarray(keypoints.points)

# def harris_keypoints(pcd):

# uniform sampling
def uniform_keypoints(pcd, voxel_size=0.05):
    down = pcd.voxel_down_sample(voxel_size)
    return np.asarray(down.points)

# repeatability
def compute_repeatability(pts1, pts2, transform, threshold=0.02):
    pts1_h = np.hstack([pts1, np.ones((len(pts1), 1))])
    pts1_trans = (transform @ pts1_h.T).T[:, :3]

    pcd2 = o3d.geometry.PointCloud()
    pcd2.points = o3d.utility.Vector3dVector(pts2)
    tree = o3d.geometry.KDTreeFlann(pcd2)

    matches = 0
    for p in pts1_trans:
        [k, idx, dist] = tree.search_knn_vector_3d(p, 1)
        if k > 0 and dist[0] < threshold**2:
            matches += 1

    return matches / len(pts1) if len(pts1) > 0 else 0


def benchmark():
    print("Computing Repeatability")
    pcd = o3d.geometry.PointCloud()