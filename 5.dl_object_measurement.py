import open3d as o3d
import numpy as np
import os

# ================= Configuration =================
BASE_DIR = r"rgbd_dataset_freiburg1_xyz"
PLY_FILENAME = "pointcloud.ply"

# Settings
LINE_RADIUS = 0.01        # Thickness of the red line
# =================================================

def align_vector_to_another(a=np.array([0, 0, 1]), b=np.array([1, 0, 0])):
    """Calculates rotation matrix to align vector a to vector b"""
    if np.array_equal(a, b): return np.eye(3)
    axis = np.cross(a, b)
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-6: return -np.eye(3)
    axis = axis / axis_norm
    angle = np.arccos(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * np.dot(K, K)

def create_cylinder_segment(p0, p1, radius, color):
    """Creates a cylinder mesh connecting two points"""
    p0, p1 = np.array(p0), np.array(p1)
    diff = p1 - p0
    length = np.linalg.norm(diff)
    if length < 1e-6: return o3d.geometry.TriangleMesh()
    
    cyl = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=length)
    cyl.paint_uniform_color(color)
    cyl.rotate(align_vector_to_another(np.array([0, 0, 1]), diff), center=[0, 0, 0])
    cyl.translate((p0 + p1) / 2)
    return cyl

def main():
    ply_path = os.path.join(BASE_DIR, PLY_FILENAME)
    if not os.path.exists(ply_path):
        print(f"Error: {ply_path} not found.")
        return

    print(f"Loading {PLY_FILENAME}...")
    pcd = o3d.io.read_point_cloud(ply_path)

    while True:
        # --- PHASE 1: PICKING ---
        print("\n" + "="*60)
        print("PHASE 1: PICK POINTS")
        print("  1. Hold [SHIFT] + [LEFT CLICK] to pick 2 points.")
        print("  2. Press [Q] to calculate and see result.")
        print("  (Press [Q] without picking to EXIT)")
        print("="*60)

        vis = o3d.visualization.VisualizerWithEditing()
        vis.create_window(window_name="Pick 2 Points (Q to Done)", width=1280, height=720)
        vis.add_geometry(pcd)
        vis.run() 
        vis.destroy_window()

        picked_indices = vis.get_picked_points()

        # Exit Condition
        if len(picked_indices) < 2:
            print("Exiting loop (Fewer than 2 points selected).")
            break

        # --- PHASE 2: DISPLAY ---
        pts = np.asarray(pcd.points)
        p1 = pts[picked_indices[0]]
        p2 = pts[picked_indices[1]]
        
        # Calculate Distance
        dist = np.linalg.norm(p2 - p1)
        dist_str = f"{dist:.4f}m"

        print(f"Distance: {dist_str}")
        print("Displaying line... Press [Q] to clear and measure again.")

        # Create Geometry
        thick_line = create_cylinder_segment(p1, p2, radius=LINE_RADIUS, color=[1, 0, 0])
        
        # Endpoints
        s1 = o3d.geometry.TriangleMesh.create_sphere(radius=LINE_RADIUS*2)
        s1.translate(p1)
        s1.paint_uniform_color([0, 1, 0]) # Green Start

        s2 = o3d.geometry.TriangleMesh.create_sphere(radius=LINE_RADIUS*2)
        s2.translate(p2)
        s2.paint_uniform_color([1, 0, 0]) # Red End

        # Show Result
        o3d.visualization.draw_geometries([pcd, thick_line, s1, s2], 
                                          window_name=f"Distance: {dist_str} (Press Q to Reset)",
                                          width=1280, height=720)
        
        # Loop restarts automatically here...

if __name__ == "__main__":
    main()