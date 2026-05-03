import open3d as o3d
import numpy as np
import time

from Factory.ErrorSurface.ISSErrorSurfaceBuilder import ISSErrorSurfaceBuilder
from Factory.ErrorMetricsStrategy.ICPMetric import ICPMetric
from Factory.IssStrategy.NmsISS import NmsISS
from Factory.IssStrategy.Open3dISS import Open3dISS
from Factory.IssStrategy.WeakISS import WeakISS
from Factory.Plotter import Plotter


def load_point_cloud():
    pcd_data = o3d.data.PCDPointCloud()
    A = o3d.io.read_point_cloud(pcd_data.path)
    return A

def run_iss_experiment(
        pcd,
        metric,
        method,
        voxel_size,
        gamma_21_range,
        gamma_32_range,
        title):

    error_surface = (ISSErrorSurfaceBuilder()
                        .set_pcd(pcd)
                        .set_metric(metric)
                        .set_voxel_size(voxel_size)
                        .set_method(method)
                        .set_gamma21(*gamma_21_range)
                        .set_gamma32(*gamma_32_range)
                        .build_iss())

    g21, g32, Z = error_surface.compute_surface()

    plotter = Plotter()
    plotter.plot_gamma_distance_scatter(title, g21, g32, Z)
    plotter.plot_surface(title, g21, g32, Z)
    plotter.plot_heatmap(title, g21, g32, Z)

if __name__ == "__main__":

    np.random.seed(42)

    pcd_data = load_point_cloud()
    """
    gamma_21 = 0.975
    gamma_32 = 0.975
    min_neighbors = 6

    #ISS

    #iss = ISS(pcd, 4, 6)

    #iss_keypoint_indices = iss.iss_keypoints(gamma_21, gamma_32, min_neighbors)
    #VisualizerWithIndeces(pcd, iss_keypoint_indices)

    #iss_keypoint_nms_indices = iss.iss_keypoints_nms(gamma_21, gamma_32, min_neighbors)
    #VisualizerWithIndeces(pcd, iss_keypoint_nms_indices)

    #iss_keypoints_open3d = iss.iss_keypoints_open3d(gamma_21, gamma_32)
    #VisualizerWithoutIndeces(pcd, iss_keypoints_open3d)

    #Harris

    harris = Harris(pcd)

    harris_keypoints = harris.harris_keypoints()
    VisualizerWithIndeces(pcd, harris_keypoints)
    """

    #-------------
    # ISS error surfaces
    #-------------
    """detector = Open3dISS(4, 6, 6)
    run_iss_experiment(pcd_data,
                       ICPMetric(),
                       detector,
                       0.02,
                       (0.8, 0.99, 2),
                       (0.8, 0.99, 2),
                       "ISS Open3D")"""

    start = time.perf_counter()
    detector = NmsISS(4, 6, 6)
    run_iss_experiment(pcd_data,
                       ICPMetric(),
                       detector,
                       0.02,
                       (0.8, 0.99, 2),
                       (0.8, 0.99, 2),
                       "ISS NMS")
    end = time.perf_counter()
    print(f"Futási idő: {end - start} másodperc")
    """detector = WeakISS(4, 6)
    run_iss_experiment(pcd_data,
                       ICPMetric(),
                       detector,
                       0.02,
                       (0.8, 0.99, 2),
                       (0.8, 0.99, 2),
                       "ISS Weak")"""
