import copy

import open3d as o3d
import numpy as np

offset = np.array([5.0, 0.0, 0.0])

big = o3d.io.read_point_cloud("D:\SZTE\MernokInfo\DiplomaISS\PointClouds\szobalampaval.ply")
small = o3d.io.read_point_cloud("D:\SZTE\MernokInfo\DiplomaISS\PointClouds\szobalampa.ply")

voxel_size = 0.05

big_down = big.voxel_down_sample(voxel_size)
small_down = small.voxel_down_sample(voxel_size)

big_down.estimate_normals(
    o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30)
)
small_down.estimate_normals(
    o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30)
)

def iss_keypoints(pcd):
    return o3d.geometry.keypoint.compute_iss_keypoints(
        pcd,
        salient_radius=6 * voxel_size,
        non_max_radius=4 * voxel_size,
        gamma_21=0.5,
        gamma_32=0.5
    )

big_kp = iss_keypoints(big_down)
small_kp = iss_keypoints(small_down)

def compute_fpfh(pcd):
    return o3d.pipelines.registration.compute_fpfh_feature(
        pcd,
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5, max_nn=100)
    )

big_fpfh = compute_fpfh(big_down)
small_fpfh = compute_fpfh(small_down)

result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
    small_down,
    big_down,
    small_fpfh,
    big_fpfh,
    mutual_filter=True,
    max_correspondence_distance=voxel_size * 2,
    estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
    ransac_n=4,
    checkers=[
        o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(voxel_size * 2)
    ],
    criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(50000, 0.999)
)

small_down.transform(result.transformation)


corr = np.asarray(result.correspondence_set)

small_used = set()
big_used = set()
unique_matches = []

for i, j in corr:
    if i not in small_used and j not in big_used:
        small_used.add(i)
        big_used.add(j)
        unique_matches.append((i, j))

unique_matches = np.array(unique_matches)


# lineset (kapcsolatok)
small_pts = np.asarray(small_down.points)
big_pts = np.asarray(big_down.points)

points = []
lines = []

for k, (i, j) in enumerate(unique_matches):
    p1 = small_pts[i] + offset   # !!!
    p2 = big_pts[j]

    points.append(p1)
    points.append(p2)

    lines.append([2 * k, 2 * k + 1])

line_set = o3d.geometry.LineSet(
    points=o3d.utility.Vector3dVector(points),
    lines=o3d.utility.Vector2iVector(lines)
)

line_set.colors = o3d.utility.Vector3dVector(
    [[1, 0, 0] for _ in lines]
)

"""
small_vis = o3d.geometry.PointCloud()
small_vis.points = o3d.utility.Vector3dVector(
    np.asarray(small_down.points) + offset
)
small_vis.paint_uniform_color([0, 1, 0])

o3d.visualization.draw_geometries(
    [big_down, small_vis, line_set],
    window_name="Separated Matching View"
)
"""
#small_vis = o3d.geometry.PointCloud()
small_vis = copy.deepcopy(small)
small_vis.points = o3d.utility.Vector3dVector(
    np.asarray(small.points) + offset
)
o3d.visualization.draw_geometries(
    [big, small_vis, line_set],
    window_name="Separated Matching View"
)
