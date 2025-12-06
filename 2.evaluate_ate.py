import numpy as np
import matplotlib.pyplot as plt
import os

# ===================== File Loading =====================

def load_tum_file(path):
    """
    Load TUM-style file:
        timestamp tx ty tz qx qy qz qw
    Returns:
        timestamps: (N,) array
        poses: (N, 7) array [tx, ty, tz, qx, qy, qz, qw]
    """
    data = []
    if not os.path.exists(path):
        print(f"Error: File not found at {path}")
        return None, None

    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            # Skip comments
            if not line or line.startswith('#'):
                continue
            
            parts = line.split()
            # TUM format usually has 8 columns
            if len(parts) >= 8:
                # Convert to float
                vals = [float(v) for v in parts[:8]]
                data.append(vals)

    if not data:
        return np.array([]), np.array([])

    data = np.array(data)
    # Sort by timestamp (column 0)
    data = data[data[:, 0].argsort()]
    
    timestamps = data[:, 0]
    poses_7d   = data[:, 1:] # tx ty tz qx qy qz qw
    return timestamps, poses_7d

# ===================== Association =====================

def associate(t_est, t_gt, max_diff=0.02):
    """
    Associates timestamps from two arrays based on nearest neighbor 
    within a maximum difference threshold.
    """
    matches = []
    j = 0
    for i, te in enumerate(t_est):
        # Move 'j' forward while the next GT timestamp is closer to 'te'
        while j + 1 < len(t_gt) and abs(t_gt[j + 1] - te) < abs(t_gt[j] - te):
            j += 1
        
        # Check if the closest match is within the threshold
        if abs(t_gt[j] - te) < max_diff:
            matches.append((i, j))
            
    return matches

# ===================== Alignment (Umeyama) =====================

def align_umeyama(model, data):
    """
    Finds the rigid transformation (R, t) that aligns 'data' to 'model'
    using SVD (Umeyama algorithm).
    
    Args:
        model: (N, 3) points (Ground Truth)
        data:  (N, 3) points (Estimated)
    """
    # 1. Compute centroids
    mu_m = np.mean(model, axis=0)
    mu_d = np.mean(data, axis=0)

    # 2. Center the data
    m_centered = model - mu_m
    d_centered = data - mu_d

    # 3. Compute Covariance Matrix
    H = d_centered.T @ m_centered

    # 4. SVD decomposition
    U, S, Vt = np.linalg.svd(H)
    
    # 5. Compute Rotation
    R = Vt.T @ U.T

    # 6. Handle reflection case (determinant must be 1)
    if np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = Vt.T @ U.T

    # 7. Compute Translation
    t = mu_m - R @ mu_d

    return R, t

# ===================== Main Metric =====================

def compute_ate_rmse(est_7d, gt_7d, matches):
    """
    Computes Absolute Trajectory Error (ATE) RMSE.
    """
    # Extract just the XYZ translation parts from the matched indices
    est_xyz = np.array([est_7d[i, :3] for i, _ in matches])
    gt_xyz  = np.array([gt_7d[j, :3]  for _, j in matches])

    # Align estimated trajectory to ground truth
    R, t = align_umeyama(gt_xyz, est_xyz)
    
    # Apply transformation: P_aligned = R * P_est + t
    est_aligned = (R @ est_xyz.T).T + t

    # Compute errors (Euclidean distance)
    errors = est_aligned - gt_xyz
    rmse = np.sqrt(np.mean(np.sum(errors**2, axis=1)))
    
    return rmse, est_aligned, gt_xyz

# ===================== Visualization =====================

def plot_trajectories(est_xyz, gt_xyz, out_path=None):
    plt.figure(figsize=(10, 8))
    
    # Plot X-Z (Top down for typical RGB-D datasets)
    plt.plot(gt_xyz[:, 0], gt_xyz[:, 2], label='Ground Truth', color='black', linewidth=2, linestyle='--')
    plt.plot(est_xyz[:, 0], est_xyz[:, 2], label='Estimated (Aligned)', color='blue', linewidth=2)
    
    # Start/End markers
    plt.scatter(gt_xyz[0, 0], gt_xyz[0, 2], c='green', s=50, marker='^', label='Start')
    plt.scatter(gt_xyz[-1, 0], gt_xyz[-1, 2], c='red', s=50, marker='x', label='End')

    plt.xlabel('x [m]')
    plt.ylabel('z [m]') 
    plt.title('Trajectory Overview (Top-Down)')
    plt.axis('equal')
    plt.legend()
    plt.grid(True)
    
    if out_path:
        plt.savefig(out_path, dpi=150)
        print(f"Plot saved to {out_path}")
    
    plt.show()

def main():
    # Path configuration (Matches your SLAM script)
    base_dir = r"rgbd_dataset_freiburg1_xyz"
    
    gt_path  = os.path.join(base_dir, 'groundtruth.txt')
    est_path = os.path.join(base_dir, 'pose_trajectory.txt')

    print(f"--- Trajectory Evaluation ---")
    print(f"Ground Truth: {gt_path}")
    print(f"Estimated:    {est_path}")

    # 1. Load Files
    t_gt, p_gt   = load_tum_file(gt_path)
    t_est, p_est = load_tum_file(est_path)

    if t_gt is None or t_est is None: return
    
    print(f"Loaded {len(t_gt)} GT poses and {len(t_est)} Estimated poses.")

    # 2. Associate Data
    matches = associate(t_est, t_gt, max_diff=0.02)
    print(f"Found {len(matches)} matches based on timestamp.")

    if len(matches) < 2:
        print("Error: Not enough matches to evaluate.")
        return

    # 3. Compute Error
    rmse, est_aligned, gt_xyz_matched = compute_ate_rmse(p_est, p_gt, matches)
    
    print(f"=================================")
    print(f"ATE RMSE: {rmse:.4f} meters")
    print(f"=================================")

    # 4. Plot
    out_plot = os.path.join(base_dir, "trajectory_comparison.png")
    plot_trajectories(est_aligned, gt_xyz_matched, out_plot)

if __name__ == "__main__":
    main()