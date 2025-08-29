import json
import cv2
from pathlib import Path
import random

"""
    本脚本用来可视化检查单帧图像的2d bbox的效果,仅测试用途.
"""

# 配置
scene_name = "scene_01__A001++seq__235ac519d522ceb4c947__2023-04-27-20-30-50"
cam_id = "104422070969"
data_root = "/limx_jeff/tos/limx_mani_data/raw_data/OakInk-v2/data"
img_dir = Path(data_root) / scene_name / cam_id
bbox_json_path = "/limx_jeff/tos/users/Jarvee/test_oakink2_data/anns/oakink2/train/can_0/bbox2d_rgb_oakink2.json"
frame_idx = 20  # 要检查的帧

# 1. 读取 bbox2d json
with open(bbox_json_path, "r") as f:
    bbox_json = json.load(f)

# 2. 找到 frame_id=0 的 annotation
ann = None
for a in bbox_json["annotation"]:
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

# 4. 给每个object分配不同颜色
color_map = {}
for box in ann["boxes2d"]:
    if box["class_name"] not in color_map:
        color_map[box["class_name"]] = [random.randint(0,255) for _ in range(3)]

# 5. 画bbox
for box in ann["boxes2d"]:
    x1, y1, x2, y2 = box["bbox"]
    color = color_map[box["class_name"]]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    cv2.putText(img, box["class_name"], (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

# 6. 保存结果
out_path = f"check_bbox2d_frame_{frame_idx}.png"
cv2.imwrite(out_path, img)
print(f"已保存可视化结果到 {out_path}")