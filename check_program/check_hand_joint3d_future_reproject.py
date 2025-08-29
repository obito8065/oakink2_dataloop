import pickle
import numpy as np
import cv2
from pathlib import Path


"""
    脚本从读取当前场景下的3d手部关键点，并将指定帧的当前点和未来点进行重投影,绘制在图像上进行可视化检查
"""


# 1. 读取pkl文件
pkl_path = "/limx_jeff/tos/limx_mani_data/raw_data/OakInk-v2/anno_preview/scene_01__A001++seq__235ac519d522ceb4c947__2023-04-27-20-30-50.pkl"
with open(pkl_path, 'rb') as f:
    data = pickle.load(f)

scene_name = "scene_01__A001++seq__235ac519d522ceb4c947__2023-04-27-20-30-50"
data_root = "/limx_jeff/tos/limx_mani_data/raw_data/OakInk-v2/data"
results_root = "/limx_jeff/tos/limx_mani_data/raw_data/OakInk-v2/results"
cam_id = "104422070969"  # egocentric
img_dir = Path(data_root) / scene_name / cam_id
joint_file_3d = Path(results_root) / 'joint_3d' / scene_name / 'egocentric' / 'hands_joints.txt'
frame_idx = 1000  # 第100帧

# 2. 读取内外参
intr_dict = data['cam_intr']['egocentric']
extr_dict = data['cam_extr']['egocentric']
frame_keys = sorted(intr_dict.keys())
print(f"intr_dict keys: {len(frame_keys)}")
print(f"extr_dict keys: {len(extr_dict.keys())}")
print(f"第{frame_idx}帧对应的key: {frame_keys[frame_idx]}")
K = np.array(intr_dict[frame_keys[frame_idx]])  # (3,3)
extr = np.array(extr_dict[frame_keys[frame_idx]])  # (4,4)

# 读取joint
all_joints_3d = []
frame_3d = []
with open(joint_file_3d, 'r') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        point = np.fromstring(line.replace('[','').replace(']',''), sep=' ')
        frame_3d.append(point)
        if len(frame_3d) == 30:
            all_joints_3d.append(np.array(frame_3d))
            frame_3d = []
all_joints_3d = np.stack(all_joints_3d)  # (num_frames, 30, 3)

# 3. 当前帧的3d点（lidar/世界坐标系）
joints_3d = all_joints_3d[frame_idx]  # (30, 3)
joints_3d = np.array(joints_3d)

# 4. 当前帧的外参
RT0 = np.array(extr_dict[frame_keys[frame_idx]])  # (4,4)

# 5. 选取可视化的关键点索引
joints_index = [1,4,10,7,13,2,11,16,19,25,22,28,17,26]  # 14个点

# 6. 投影当前帧的3d点到当前帧2d
points3d = joints_3d[joints_index]
points3d_homo = np.concatenate([points3d, np.ones((points3d.shape[0], 1))], axis=1)  # (14, 4)
# 世界坐标->当前帧相机坐标
# points_cam0 = (RT0 @ points3d_homo.T).T[:, :3]
points_cam0 = points3d
# 相机坐标->像素
points2d = (K @ points_cam0.T).T
points2d = points2d[:, :2] / points2d[:, 2:3]

# 7. 投影未来101帧的3d点到当前帧2d
future_points2d = [[] for _ in range(len(joints_index))]
for offset in range(1, 102):  # 未来101帧
    idx_f = frame_idx + offset
    if idx_f >= all_joints_3d.shape[0]:
        break
    joints3d_f = all_joints_3d[idx_f][joints_index]  # (14, 3)
    joints3d_f_homo = np.concatenate([joints3d_f, np.ones((joints3d_f.shape[0], 1))], axis=1)  # (14, 4)
    RT_f = np.array(extr_dict[frame_keys[idx_f]])
    # 未来帧lidar->世界->当前帧相机
    joints3d_world = (np.linalg.inv(RT_f) @ joints3d_f_homo.T).T  # (14, 4)
    joints3d_in_cur = (RT0 @ joints3d_world.T).T[:, :3]  # (14, 3)
    # 投影到当前帧像素
    points2d_f = (K @ joints3d_in_cur.T).T
    points2d_f = points2d_f[:, :2] / points2d_f[:, 2:3]
    for j in range(len(joints_index)):
        future_points2d[j].append(points2d_f[j])

# 8. 可视化
png_files = sorted([f for f in img_dir.glob('*.png')])
img = cv2.imread(str(png_files[frame_idx]))
# 当前帧点为蓝色
for i, (x, y) in enumerate(points2d):
    cv2.circle(img, (int(x), int(y)), 6, (255, 0, 0), -1)
    cv2.putText(img, str(i), (int(x)+8, int(y)-8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)
# 未来帧点为绿色
for j in range(len(joints_index)):
    for pt in future_points2d[j]:
        x, y = pt
        cv2.circle(img, (int(x), int(y)), 2, (0, 255, 0), -1)
cv2.imwrite("/limx_jeff/tos/users/Jarvee/OakInk2/Data_wash/output_joint_videos/debug_hand_joints_100_proj_future.png", img)
print("已保存投影结果到 debug_hand_joints_100_proj_future.png")