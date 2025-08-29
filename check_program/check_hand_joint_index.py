import cv2
import numpy as np
from pathlib import Path

"""
    本脚本用来可视化检查单帧图像的3d手部关键点的重投影效果,确认左右手的每个手指关键点索引,仅测试用途.
"""

# 配置
scene_name = "scene_02__A004++seq__a434fa715015ec6ad1e7__2023-04-28-19-37-32"
data_root = "/limx_jeff/tos/limx_mani_data/raw_data/OakInk-v2/data"
results_root = "/limx_jeff/tos/limx_mani_data/raw_data/OakInk-v2/results"
cam_id = "104422070969"  # egocentric
img_dir = Path(data_root) / scene_name / cam_id
joint_file = Path(results_root) / 'joint' / scene_name / 'egocentric' / 'hands_joints.txt'
joint_file_3d = Path(results_root) / 'joint_3d' / scene_name / 'egocentric' / 'hands_joints.txt'
frame_idx = 70  # 第100帧

# 读取图片
png_files = sorted([f for f in img_dir.glob('*.png')])
img = cv2.imread(str(png_files[frame_idx]))

# 读取joint
all_joints = []
frame = []
with open(joint_file, 'r') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        point = np.fromstring(line.replace('[','').replace(']',''), sep=' ')
        frame.append(point)
        if len(frame) == 30:
            all_joints.append(np.array(frame))
            frame = []
joints = all_joints[frame_idx]  # (30, 2)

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


print(f"joints : {joints}")
print(f"joints_3d : {joints_3d}")
# 只画左手（0~14）
# left_hand = joints[:15]
# for i, (x, y) in enumerate(left_hand):
#     cv2.circle(img, (int(x), int(y)), 6, (0, 255, 0), -1)
#     cv2.putText(img, str(i), (int(x)+8, int(y)-8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)

# # 只画右手（0~14）
# right_hand = joints[15:]
# for i, (x, y) in enumerate(right_hand):
#     cv2.circle(img, (int(x), int(y)), 6, (0, 165, 255), -1)
#     cv2.putText(img, str(i), (int(x)+8, int(y)-8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

hand = joints
for i, (x, y) in enumerate(hand):
    cv2.circle(img, (int(x), int(y)), 6, (0, 165, 255), -1)
    cv2.putText(img, str(i), (int(x)+8, int(y)-8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

cv2.imwrite("/limx_jeff/tos/users/Jarvee/OakInk2/Data_wash/output_joint_videos/debug_hand_joints_100.png", img)

print("已保存 /limx_jeff/tos/users/Jarvee/OakInk2/Data_wash/output_joint_videos/debug_hand_joints_100_all.png，左手绿色+蓝字，右手橙色+红字，索引均为0~14。")