import json
import cv2
from pathlib import Path

"""
    脚本从生成的traj的json文件中读取2d轨迹，并将指定帧的当前点和未来点绘制在图像上进行可视化检查
"""

# 配置
scene_name = "scene_01__A001++seq__235ac519d522ceb4c947__2023-04-27-20-30-50"
cam_id = "104422070969"
data_root = "/limx_jeff/tos/limx_mani_data/raw_data/OakInk-v2/data"
img_dir = Path(data_root) / scene_name / cam_id
traj_json_path = "/limx_jeff/tos/users/Jarvee/test_oakink2_data/anns/oakink2/train/can_0/traj2d_rgb_oakink2.json"
frame_idx = 995  # 要检查的帧

# 1. 读取 traj2d json
with open(traj_json_path, "r") as f:
    traj_json = json.load(f)

# 2. 找到 frame_id=1000 的 annotation
ann = None
for a in traj_json["annotation"]:
    if a["frame_id"] == frame_idx:
        ann = a
        break
if ann is None:
    raise ValueError(f"未找到 frame_id={frame_idx} 的标注")

# 3. 读取图片
png_files = sorted([f for f in img_dir.glob('*.png')])
if frame_idx >= len(png_files):
    raise ValueError(f"frame_idx {frame_idx} 超出图片数量 {len(png_files)}")
img = cv2.imread(str(png_files[frame_idx]))

# 4. 可视化每个手指的当前帧（蓝色）和未来帧（绿色）
for traj in ann["trajs2d"]:
    pts = traj["traj"]
    if not pts:
        continue
    # 当前帧点（蓝色大点）
    x0, y0 = pts[0]
    cv2.circle(img, (int(x0), int(y0)), 6, (255, 0, 0), -1)
    # 未来帧点（绿色小点）
    for x, y in pts[1:]:
        cv2.circle(img, (int(x), int(y)), 2, (0, 255, 0), -1)

# 5. 保存结果
out_path = f"check_traj2d_frame_{frame_idx}.png"
cv2.imwrite(out_path, img)
print(f"已保存可视化结果到 {out_path}")