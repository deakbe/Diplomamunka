random_seed = 42

salient_radius = 4
non_max_radius = 6
min_neighbors = 6
voxel_size = 0.02

"""
ISS error surface
"""
#ground_truth_metric, icp_metric
error_metric = "ground_truth_metric"
gamma_21_range = (0.8, 0.99, 2)
gamma_32_range = (0.8, 0.99, 2)
max_dist = 0.05

"""
Threshold strategy
"""
#percentile, mean_std, fixed
threshold_method = "percentile"
fixed_threshold = 0.01
percentile_threshold = 95
k_threshold = 2.5

"""
Hessian
"""
response_threshold=0.001
eigen_ratio_threshold=6.0

sigma=1.0