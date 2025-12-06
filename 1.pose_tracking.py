import os
import math
import numpy as np
import cv2
import sys

# ===================== Pose helpers =====================

def pose_identity():
    return np.eye(4, dtype=np.float64)

def pose_inv(T):
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv

def compute_motion_model(curr_pose, prev_pose):
    if prev_pose is None:
        return curr_pose
    T_rel = curr_pose @ pose_inv(prev_pose)
    T_pred = T_rel @ curr_pose
    return T_pred

# ===================== Camera model =====================

class Camera:
    def __init__(self, fx, fy, cx, cy, width, height):
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.width = width
        self.height = height

    def K(self):
        return np.array([
            [self.fx, 0,        self.cx],
            [0,       self.fy,  self.cy],
            [0,       0,        1     ]
        ], dtype=np.float64)

# ===================== Frame + dataset =====================

class RGBDFrame:
    def __init__(self, color, depth, ts):
        self.color = color
        self.depth = depth
        self.ts    = ts
        self.kps   = None 
        self.desc  = None 
        self.T_wc  = pose_identity() 

class TumRgbdDataset:
    def __init__(self, base_dir, max_dt=0.02):
        self.base_dir = base_dir
        self.rgb_list = self._read_list(os.path.join(base_dir, "rgb.txt"))
        self.depth_list = self._read_list(os.path.join(base_dir, "depth.txt"))
        self.pairs = self._associate(self.rgb_list, self.depth_list, max_dt=max_dt)
        self.idx = 0

    def _read_list(self, filename):
        data = {}
        if not os.path.exists(filename):
            print(f"Error: {filename} not found.")
            sys.exit(1)
        with open(filename, 'r') as f:
            for line in f:
                line = line.strip()
                if len(line) == 0 or line[0] == '#':
                    continue
                parts = line.split()
                t = float(parts[0])
                data[t] = parts[1]
        return data

    def _associate(self, rgb_dict, depth_dict, max_dt=0.02):
        rgb_times = sorted(rgb_dict.keys())
        depth_times = sorted(depth_dict.keys())
        pairs = []
        j = 0
        for i, t_rgb in enumerate(rgb_times):
            while j + 1 < len(depth_times) and abs(depth_times[j+1] - t_rgb) < abs(depth_times[j] - t_rgb):
                j += 1
            if abs(depth_times[j] - t_rgb) < max_dt:
                pairs.append((t_rgb, depth_times[j]))
        return pairs

    def __len__(self):
        return len(self.pairs)

    def next(self):
        if self.idx >= len(self.pairs):
            return None
        t_rgb, t_depth = self.pairs[self.idx]
        self.idx += 1
        rgb_file   = os.path.join(self.base_dir, self.rgb_list[t_rgb])
        depth_file = os.path.join(self.base_dir, self.depth_list[t_depth])

        if not os.path.exists(rgb_file):
            return None
        color = cv2.imread(rgb_file, cv2.IMREAD_COLOR)
        depth = cv2.imread(depth_file, cv2.IMREAD_UNCHANGED)
        return RGBDFrame(color, depth, t_rgb)

# ===================== Map representation =====================

class MapPoint:
    def __init__(self, position_w, descriptor):
        self.position = position_w.astype(np.float32)
        self.desc = descriptor.copy()

class Map3D:
    def __init__(self):
        self.points = [] 
        self.descs = None
        # IMPROVEMENT 1: CrossCheck=False because we will do Ratio Test manually
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    def rebuild_descriptors(self):
        if len(self.points) == 0:
            self.descs = None
            return
        self.descs = np.vstack([p.desc for p in self.points])

    def add_points(self, positions_w, descriptors, limit=200):
        if positions_w is None or descriptors is None: return
        
        # Subsample if too many
        if positions_w.shape[0] > limit:
            indices = np.random.choice(positions_w.shape[0], limit, replace=False)
            positions_w = positions_w[indices]
            descriptors = descriptors[indices]

        for i in range(positions_w.shape[0]):
            self.points.append(MapPoint(positions_w[i], descriptors[i]))
        
        self.rebuild_descriptors()

    def match_frame(self, frame_desc, frame_kps):
        if self.descs is None or frame_desc is None:
            return np.zeros((0, 3)), np.zeros((0, 2))

        # IMPROVEMENT 1: knnMatch + Lowe's Ratio Test
        # Request 2 best matches for every feature
        matches = self.matcher.knnMatch(self.descs, frame_desc, k=2)
        
        good_matches = []
        ratio_thresh = 0.75  # Strictness (lower is stricter)
        
        for m_list in matches:
            if len(m_list) == 2:
                m, n = m_list
                # If best match is much closer than second best, it's distinct
                if m.distance < ratio_thresh * n.distance:
                    good_matches.append(m)

        # Sort by distance just in case
        good_matches = sorted(good_matches, key=lambda x: x.distance)
        good_matches = good_matches[:600] # Cap valid matches

        pts3d = []
        pts2d = []
        for m in good_matches:
            pts3d.append(self.points[m.queryIdx].position)
            pts2d.append(frame_kps[m.trainIdx].pt)

        return np.array(pts3d, dtype=np.float32), np.array(pts2d, dtype=np.float32)

# ===================== Utils =====================

def frame_3d_points_world(frame, cam, T_wc):
    if frame.depth is None or frame.color is None:
        return None, None
        
    h, w = frame.depth.shape
    pts_w = []
    descs = []
    
    depth_scale = 5000.0
    
    for i, kp in enumerate(frame.kps):
        u, v = int(kp.pt[0]), int(kp.pt[1])
        if 0 <= u < w and 0 <= v < h:
            d_raw = frame.depth[v, u]
            if d_raw == 0: continue
            
            z = d_raw / depth_scale
            if z > 3.5: continue # Ignore far points (noisy on Kinect)
            if z < 0.3: continue # Ignore too close
            
            x = (u - cam.cx) * z / cam.fx
            y = (v - cam.cy) * z / cam.fy
            Pc = np.array([x, y, z])
            Pw = T_wc[:3, :3] @ Pc + T_wc[:3, 3]
            
            pts_w.append(Pw)
            descs.append(frame.desc[i])
            
    if not pts_w: return None, None
    return np.array(pts_w, dtype=np.float32), np.array(descs)

def save_trajectory(trajectory, filename):
    with open(filename, 'w') as f:
        f.write("# timestamp tx ty tz qx qy qz qw\n")
        for ts, T in trajectory:
            R = T[:3, :3]
            t = T[:3, 3]
            qw = math.sqrt(max(0, 1 + R[0,0] + R[1,1] + R[2,2])) / 2.0
            qx = (R[2,1] - R[1,2]) / (4.0 * qw) if qw > 0 else 0
            qy = (R[0,2] - R[2,0]) / (4.0 * qw) if qw > 0 else 0
            qz = (R[1,0] - R[0,1]) / (4.0 * qw) if qw > 0 else 0
            f.write(f"{ts:.6f} {t[0]:.4f} {t[1]:.4f} {t[2]:.4f} {qx:.4f} {qy:.4f} {qz:.4f} {qw:.4f}\n")

# ===================== Main =====================

def run_slam(base_dir):
    width, height = 640, 480
    fx, fy, cx, cy = 517.3, 516.5, 318.6, 255.3
    cam = Camera(fx, fy, cx, cy, width, height)
    
    dataset = TumRgbdDataset(base_dir)
    print(f"Dataset: {len(dataset)} frames.")
    
    slam_map = Map3D()
    # Increase features slightly for better coverage
    orb = cv2.ORB_create(nfeatures=3000)
    
    trajectory = []
    
    curr = dataset.next()
    if not curr: return
    
    curr.kps, curr.desc = orb.detectAndCompute(curr.color, None)
    curr.T_wc = pose_identity()
    
    pts_w, descs = frame_3d_points_world(curr, cam, curr.T_wc)
    if pts_w is not None:
        slam_map.add_points(pts_w, descs, limit=800)
    
    trajectory.append((curr.ts, curr.T_wc))
    
    prev_pose = curr.T_wc
    prev_prev_pose = curr.T_wc
    last_keyframe_pose = curr.T_wc.copy()

    print("Starting Optimized Tracking Loop...")

    while True:
        curr = dataset.next()
        if curr is None: break
        
        curr.kps, curr.desc = orb.detectAndCompute(curr.color, None)
        
        pts3d, pts2d = slam_map.match_frame(curr.desc, curr.kps)
        
        is_tracking_good = False
        
        if len(pts3d) < 15:
            curr.T_wc = prev_pose 
        else:
            guess_T_wc = compute_motion_model(prev_pose, prev_prev_pose)
            guess_T_cw = pose_inv(guess_T_wc)
            
            rvec_guess, _ = cv2.Rodrigues(guess_T_cw[:3, :3])
            tvec_guess = guess_T_cw[:3, 3].reshape(3, 1).astype(np.float64)
            rvec_guess = rvec_guess.astype(np.float64)
            
            # IMPROVEMENT 2: Stricter Reprojection Error (1.5px instead of 4.0px)
            success, rvec, tvec, inliers = cv2.solvePnPRansac(
                pts3d, pts2d, cam.K(), None,
                rvec=rvec_guess, tvec=tvec_guess, 
                useExtrinsicGuess=True,
                iterationsCount=150, 
                reprojectionError=1.5, # Very strict!
                confidence=0.99,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
            
            if success:
                # IMPROVEMENT 3: Refine solution using Levenberg-Marquardt on inliers
                if inliers is not None and len(inliers) > 5:
                    rvec, tvec = cv2.solvePnPRefineLM(
                        pts3d[inliers], pts2d[inliers], cam.K(), None, rvec, tvec
                    )

                R, _ = cv2.Rodrigues(rvec)
                T_cw = np.eye(4)
                T_cw[:3, :3] = R
                T_cw[:3, 3] = tvec.flatten()
                curr.T_wc = pose_inv(T_cw)
                is_tracking_good = True
            else:
                curr.T_wc = prev_pose

        # IMPROVEMENT 4: Better Keyframe Logic (Translation OR Rotation)
        # Calculate motion delta
        T_delta = pose_inv(last_keyframe_pose) @ curr.T_wc
        dist = np.linalg.norm(T_delta[:3, 3])
        # Rotation magnitude (angle)
        R_delta = T_delta[:3, :3]
        angle = np.arccos(np.clip((np.trace(R_delta) - 1)/2, -1, 1))
        
        # New keyframe if moved 5cm OR rotated ~5 degrees (0.1 rad)
        if (dist > 0.05 or angle > 0.1) and is_tracking_good: 
            pts_w, descs = frame_3d_points_world(curr, cam, curr.T_wc)
            if pts_w is not None:
                slam_map.add_points(pts_w, descs, limit=300)
            last_keyframe_pose = curr.T_wc.copy()
            
        trajectory.append((curr.ts, curr.T_wc))
        
        prev_prev_pose = prev_pose
        prev_pose = curr.T_wc
        
        if dataset.idx % 50 == 0:
            print(f"Processed {dataset.idx} frames... Map size: {len(slam_map.points)}")

    out_file = os.path.join(base_dir, "pose_trajectory.txt")
    save_trajectory(trajectory, out_file)
    print(f"Done. Trajectory saved to {out_file}")

if __name__ == "__main__":
    dataset_path = r"rgbd_dataset_freiburg1_xyz"
    run_slam(dataset_path)