import open3d as o3d
import os
import sys

# ================= Configuration =================
# Same directory as in your build_point_cloud.py
BASE_DIR = r"rgbd_dataset_freiburg1_xyz"
PLY_FILENAME = "pointcloud.ply"
# =================================================

def main():
    ply_path = os.path.join(BASE_DIR, PLY_FILENAME)

    if not os.path.exists(ply_path):
        print(f"Error: Point cloud file not found at: {ply_path}")
        print("Please run 'build_point_cloud.py' first to generate it.")
        return

    print(f"Loading point cloud from {ply_path}...")
    try:
        # Load the point cloud
        pcd = o3d.io.read_point_cloud(ply_path)
    except Exception as e:
        print(f"Failed to load file using Open3D. Error: {e}")
        return

    if pcd.is_empty():
        print("Warning: The loaded point cloud is empty.")
        return

    print(f"Successfully loaded {len(pcd.points)} points.")
    
    # Visualization setup
    print("\nControls:")
    print("  [Mouse Left Drag]  : Rotate")
    print("  [Mouse Ctrl+Drag]  : Pan")
    print("  [Mouse Wheel]      : Zoom")
    print("  [+/-]              : Increase/Decrease point size")
    print("  [Q]                : Close window\n")

    # Create visualizer to set properties
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="RGB-D Point Cloud", width=1280, height=720)
    
    # Add geometry
    vis.add_geometry(pcd)
    
    # Optional: Set rendering options (e.g., black background looks better for colored points)
    opt = vis.get_render_option()
    opt.background_color = np.asarray([0, 0, 0]) # Black background
    opt.point_size = 2.0
    
    # To handle the coordinate system difference (Open3D vs OpenCV/TUM)
    # OpenCV cameras look down +Z, Open3D cameras look down -Z. 
    # We flip the view to make it intuitive.
    view_ctl = vis.get_view_control()
    view_ctl.set_front([0, 0, -1])
    view_ctl.set_up([0, -1, 0])
    
    vis.run()
    vis.destroy_window()

if __name__ == "__main__":
    # Import numpy here to avoid dependency if open3d is missing
    try:
        import numpy as np
    except ImportError:
        print("Error: numpy is required. pip install numpy")
        sys.exit(1)
        
    main()