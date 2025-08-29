import pickle
import numpy as np
import cv2
from pathlib import Path

"""
    本脚本用来可视化检查单帧图像的3d手部关键点的重投影效果,仅测试用途.

"""

# 1. 读取pkl文件
pkl_path = "/limx_jeff/tos/limx_mani_data/raw_data/OakInk-v2/anno_preview/scene_02__A004++seq__a434fa715015ec6ad1e7__2023-04-28-19-37-32.pkl"
with open(pkl_path, 'rb') as f:
    data = pickle.load(f)

scene_name = "scene_02__A004++seq__a434fa715015ec6ad1e7__2023-04-28-19-37-32"
data_root = "/limx_jeff/tos/limx_mani_data/raw_data/OakInk-v2/data"
results_root = "/limx_jeff/tos/limx_mani_data/raw_data/OakInk-v2/results"
# cam_id = "104422070969"  # egocentric
# cam_name = "egocentric"

cam_id = "104422071041"
cam_name = "allocentric_top"
img_dir = Path(data_root) / scene_name / cam_id
joint_file = Path(results_root) / 'joint' / scene_name / cam_name/ 'hands_joints.txt'
joint_file_3d = Path(results_root) / 'joint_3d' / scene_name / cam_name / 'hands_joints.txt'
frame_idx = 100  # 第100帧


# 2. 读取第100帧的egocentric相机内外参
intr_dict = data['cam_intr'][cam_name]
extr_dict = data['cam_extr'][cam_name]
frame_keys = sorted(intr_dict.keys())
print(f"intr_dict keys: {len(frame_keys)}")
print(f"extr_dict keys: {len(extr_dict.keys())}")
print(f"第{frame_idx}帧对应的key: {frame_keys[frame_idx]}")
K = np.array(intr_dict[frame_keys[frame_idx]])  # (3,3)
extr = np.array(extr_dict[frame_keys[frame_idx]])  # (4,4)
print(f"K:\n{K}")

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
joints_3d = all_joints_3d[frame_idx]  # (30, 3)
print(f"all_joints_3d : {joints_3d}")

# 3. joints_3d 已经是 (30, 3)
# 如果不是numpy数组，先转一下
joints_3d = np.array(joints_3d)  # (30, 3)

# 4. 世界坐标 -> 相机坐标
# joints_3d_homo = np.concatenate([joints_3d, np.ones((joints_3d.shape[0], 1))], axis=1)  # (30, 4)
# joints_cam = (extr @ joints_3d_homo.T).T[:, :3]  # (30, 3)
joints_cam = joints_3d



# 5. 相机坐标 -> 像素坐标
joints_2d_homo = (K @ joints_cam.T).T  # (30, 3)
joints_2d_proj = joints_2d_homo[:, :2] / joints_2d_homo[:, 2:3]  # (30, 2)
joints_index = [1,4,10,7,13,2,11,16,19,25,22,28, 17,26]
joints_2d_proj = joints_2d_proj[joints_index]
# print(f"joints_2d_proj:{joints_2d_proj}")
# 6. 可视化
# 读取图片
png_files = sorted([f for f in img_dir.glob('*.png')])
img = cv2.imread(str(png_files[frame_idx]))
print(f"img.shape:{img.shape}")
for i, (x, y) in enumerate(joints_2d_proj):
    cv2.circle(img, (int(x), int(y)), 1, (255, 0, 0), -1)
    cv2.putText(img, str(i), (int(x)+8, int(y)-8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)

cv2.imwrite("/limx_jeff/tos/users/Jarvee/OakInk2/Data_wash/output_joint_videos/allocentric_top_debug_hand_joints_100_proj.png", img)
print("已保存投影结果到 debug_hand_joints_100_proj.png")

"""


"""
