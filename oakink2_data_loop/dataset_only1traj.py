import os
import cv2
import numpy as np
import json
import pickle
from pathlib import Path
from tqdm import tqdm
import subprocess
import torch
from oakink2_toolkit.dataset import OakInk2__Dataset
from tqdm import tqdm
import datetime
import re
import sys


class OakInk2Converter:
    def __init__(self, config):
        self.raw_data_root = Path(config['raw_data_root'])
        self.scene_name = config['scene_name']
        self.output_dir = Path(config['output_dir'])
        self.anns_dir = Path(config['anns_dir'])
        self.cam_id = config.get('cam_id', "104422070969")
        self.cam_name = config.get('cam_name', "egocentric")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.anns_dir.mkdir(parents=True, exist_ok=True)
        # 自动推导
        self.data_root = self.raw_data_root / "data"
        self.results_root = self.raw_data_root / "results"
        self.pkl_path = self.raw_data_root / "anno_preview" / f"{self.scene_name}.pkl"

    def save_video_with_opencv(self, img_dir, output_path, fps=30):
        png_files = sorted([f for f in img_dir.glob('*.png')])
        if not png_files:
            print(f"未找到图片: {img_dir}")
            return
        first_img = cv2.imread(str(png_files[0]))
        height, width = first_img.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        for f in tqdm(png_files, desc="Encoding video"):
            img = cv2.imread(str(f))
            out.write(img)
        out.release()

    def extract_bbox_from_mask(self,mask_path):
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f"未找到mask: {mask_path}")
            return None
        if mask.max() == 0:
            # print(f"mask全黑: {mask_path}")
            return None
        ys, xs = np.where(mask > 127)
        if len(xs) == 0 or len(ys) == 0:
            # print(f"mask无白色区域: {mask_path}")
            return None
        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
        # print(f"bbox from {mask_path}: [{x1}, {y1}, {x2}, {y2}]")
        return [int(x1), int(y1), int(x2), int(y2)]

    def save_bbox2d_annotations(self):


        # 路径配置
        mask_root = self.results_root / "masks" / self.scene_name / self.cam_name
        part_desc_path = self.raw_data_root / "object_affordance" / "part_desc.json"
        with open(part_desc_path, 'r') as f:
            part_desc = json.load(f)

        # 获取所有object文件夹
        obj_folders = [f for f in mask_root.iterdir() if f.is_dir()]
        obj_id_to_name = {k: v["obj_name"] for k, v in part_desc.items()}

        # 1. 收集所有raw_id到object的mask路径
        rawid_to_objmask = dict()
        for obj_folder in obj_folders:
            obj_id = obj_folder.name
            for mask_file in obj_folder.glob("*.png"):
                stem = mask_file.stem
                raw_id = None
                if stem.isdigit():
                    raw_id = stem
                else:
                    m = re.match(r"seg_egocentric_(\d+)_", stem)
                    if m:
                        raw_id = m.group(1)
                if raw_id is not None:
                    if raw_id not in rawid_to_objmask:
                        rawid_to_objmask[raw_id] = []
                    rawid_to_objmask[raw_id].append((obj_id, mask_file))

        # 2. 按raw_id排序，合并同帧所有object
        sorted_rawids = sorted(rawid_to_objmask.keys(), key=lambda x: int(x))
        img_dir = self.data_root / self.scene_name / self.cam_id
        first_img = cv2.imread(str(sorted(img_dir.glob('*.png'))[0]))
        height, width = first_img.shape[:2]

        annotation = []
        for frame_id, raw_id in tqdm(enumerate(sorted_rawids), desc="Processing frames for bbox2d",dynamic_ncols=True, ascii=True, file=sys.stdout):
            boxes2d = []
            for obj_id, mask_path in rawid_to_objmask[raw_id]:
                bbox = self.extract_bbox_from_mask(mask_path)
                if bbox is not None:
                    class_name = obj_id_to_name.get(obj_id, obj_id)
                    boxes2d.append({
                        "class_name": class_name,
                        "bbox": bbox
                    })
            annotation.append({
                "path": str(img_dir / "rgb.mp4"),
                "frame_id": frame_id,
                "raw_id": raw_id,
                "method_name": "oakink2",
                "width": width,
                "height": height,
                "boxes2d": boxes2d
            })

        bbox2d_json = {
            "date": int(datetime.datetime.now().strftime("%Y%m%d")),
            "description": "oakink2原生数据，从mask中提取目标object的矩形框",
            "version": "v1",
            "annotation": annotation
        }
        out_json_path = self.anns_dir / "bbox2d_rgb_oakink2.json"
        with open(out_json_path, "w") as f:
            json.dump(bbox2d_json, f, indent=2, ensure_ascii=False)
        print(f"已保存2D bbox标注到 {out_json_path}")

    def save_traj_annotations(self,out_json_path):
        
        
        # 读取bbox2d_rgb_oakink2.json，建立raw_id到frame_id的映射
        bbox_json_path = out_json_path
        with open(bbox_json_path, "r") as f:
            bbox_json = json.load(f)
        rawid2frameid = {ann["raw_id"]: ann["frame_id"] for ann in bbox_json["annotation"]}
        # print(f"rawid2frameid:{rawid2frameid}")

        # 路径配置
        desc_info_path = self.raw_data_root / "program" / "desc_info" / f"{self.scene_name}.json"
        joint_file_3d = self.results_root / "joint_3d" / self.scene_name / self.cam_name / "hands_joints.txt"
        img_dir = self.data_root / self.scene_name / self.cam_id
        video_path = img_dir / "rgb.mp4"
        out_json_path = self.anns_dir / "traj2d_rgb_oakink2.json"

        # 读取desc_info
        with open(desc_info_path, 'r') as f:
            desc_info = json.load(f)

        # 读取joint_3d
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

        # 读取内外参
        with open(self.pkl_path, 'rb') as f:
            data = pickle.load(f)
        intr_dict = data['cam_intr'][self.cam_name]
        extr_dict = data['cam_extr'][self.cam_name]
        frame_keys = sorted(intr_dict.keys())
        # 读取图片宽高
        first_img = cv2.imread(str(sorted(img_dir.glob('*.png'))[0]))
        height, width = first_img.shape[:2]

        # 关键点索引与class_name映射
        left_indices = [1,4,7,10,13,2,11]
        right_indices = [16,19,22,25,28,17,26]
        left_names = [
            "LEFT_INDEX_FINGER_TIP",
            "LEFT_MIDDLE_FINGER_TIP",
            "LEFT_PINKY_FINGER_TIP",
            "LEFT_RING_FINGER_TIP",
            "LEFT_THUMB_TIP",
            "LEFT_MIDDLE_FINGER_MCP",
            "LEFT_THUMB_MCP"
        ]
        right_names = [
            "RIGHT_INDEX_FINGER_TIP",
            "RIGHT_MIDDLE_FINGER_TIP",
            "RIGHT_PINKY_FINGER_TIP",
            "RIGHT_RING_FINGER_TIP",
            "RIGHT_THUMB_TIP",
            "RIGHT_MIDDLE_FINGER_MCP",
            "RIGHT_THUMB_MCP"
        ]
        class_names = left_names + right_names
        all_indices = left_indices + right_indices

        # 1. 解析desc_info，获得每个task的帧区间
        task_segments = []
        for k, v in desc_info.items():
            # k 形如 (None, (1095, 1467)) 或 ((1595, 2340), None)
            m = re.match(r"\((None|\(\d+, \d+\)), \(?(\d+), (\d+)\)?\)", k)
            if m:
                start = int(m.group(2))
                end = int(m.group(3))
            else:
                # 兼容 (None, (1095, 1467)) 这种
                nums = re.findall(r"\d+", k)
                if len(nums) == 2:
                    start, end = map(int, nums)
                else:
                    continue
            task_segments.append((start, end, v["seg_desc"], v.get("seg_desc_zh", "")))
        print(f"共找到 {len(task_segments)} 个task段")
        print(f"task_segments: {task_segments}")
        # 2. 遍历每个task段，生成annotation
        annotation = []
        for seg_idx, (start_rawid, end_rawid, seg_desc, seg_desc_zh) in tqdm(enumerate(task_segments)):
            # 找到rawid对应的joint帧索引
            # 假设rawid和joint帧一一对应（如rawid=1095对应joint_3d第1095帧）
            # 如果有rawid->joint帧id的映射，请在此处替换
            # print(f"Processing segment {seg_idx}: raw_id {start_rawid} to {end_rawid}, desc: {seg_desc}")
            for raw_id in range(start_rawid, end_rawid+1):
                raw_id_str = str(raw_id)
                if raw_id_str not in rawid2frameid:
                    # print(f"跳过: raw_id {raw_id_str} 不在 rawid2frameid")
                    continue
                frame_id = rawid2frameid[raw_id_str]
                if frame_id >= len(all_joints_3d):
                    print(f"跳过: frame_id {frame_id} >= joints帧数 {len(all_joints_3d)}")
                    continue

                # print(f"frame_id:{frame_id}, raw_id: {raw_id}")
                joints3d = all_joints_3d[frame_id] # (30, 3)
                # 取7+7个点
                points3d = joints3d[all_indices]  # (14, 3)
                # 取内外参
                # print(f"frame_id:{frame_id}")
                # key = str(frame_id)
                key = int(raw_id)
                if key not in intr_dict or key not in extr_dict:
                    print(f"跳过: key {key} 不在 intr_dict 或 extr_dict")
                    continue
                K = np.array(intr_dict[key])  # (3, 3)
                R = np.array(extr_dict[key])  # (4, 4)
                
                # print(f"Frame {frame_id} (raw_id {raw_id}): K={K}, R={R}")
                # 投影到2d
                points2d = project_points(points3d, K, R)  # (14, 2)
                
                # 组装traj2d
                trajs2d = []
                for i, name in enumerate(class_names):
                    trajs2d.append({
                        "class_name": name,
                        "traj": [points2d[i].tolist()]
                    })
                annotation.append({
                    "path": str(video_path),
                    "frame_id": frame_id,
                    "raw_id": raw_id,
                    "method_name": "oakink2",
                    "width": width,
                    "height": height,
                    # "seg_desc": seg_desc,
                    # "seg_desc_zh": seg_desc_zh,
                    "trajs2d": trajs2d
                })

        traj2d_json = {
            "date": int(datetime.datetime.now().strftime("%Y%m%d")),
            "description": "人手关键点轨迹，oakink2数据集原生",
            "version": "v1",
            "annotation": annotation
        }
        with open(out_json_path, "w") as f:
            json.dump(traj2d_json, f, indent=2, ensure_ascii=False)
        print(f"已保存2D traj标注到 {out_json_path}")

    def convert(self):
        img_dir = self.data_root / self.scene_name / self.cam_id
        depth_dir = self.results_root / "depth" / self.scene_name / self.cam_name
        joint_file_3d = self.results_root / "joint_3d" / self.scene_name / self.cam_name / "hands_joints.txt"

        # 1. 读取pkl，获得每帧内外参
        with open(self.pkl_path, 'rb') as f:
            data = pickle.load(f)
        intr_dict = data['cam_intr'][self.cam_name]
        extr_dict = data['cam_extr'][self.cam_name]

        frame_keys = sorted(intr_dict.keys())
        print(f"帧数: {len(frame_keys)}")

        out_json_path = "/limx_jeff/tos/users/Jarvee/test_oakink2_data/anns/oakink2/train/can_0/bbox2d_rgb_oakink2.json"
        self.save_traj_annotations(out_json_path) #执行 traj提取并保存

        return 0
        
        self.save_bbox2d_annotations() # 执行2D bbox提取并保存

        
        # 2. 读取3d joints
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

        # 3. 只保留左右手各7个点
        left_indices = [1,4,10,7,13,2,11]
        right_indices = [16,19,25,22,28,17,26]
        left_hand_7 = all_joints_3d[:, left_indices, :]  # (num_frames, 7, 3)
        right_hand_7 = all_joints_3d[:, right_indices, :]  # (num_frames, 7, 3)

        # 4. 读取所有RGB图片，编码为AV1 mp4
        png_files = sorted([f for f in img_dir.glob('*.png')])
        video_out_path = self.output_dir / "video.mp4"
        self.save_video_with_opencv(img_dir, video_out_path)

        # 5. 读取所有深度图，保存为depth.npy
        depth_pngs = sorted(depth_dir.glob('*.png'))
        depth_imgs = [cv2.imread(str(f), cv2.IMREAD_UNCHANGED) for f in depth_pngs]
        depth_arr = np.stack(depth_imgs)  # (num_frames, H, W)
        np.save(self.output_dir / "depth.npy", depth_arr)

        # 6. 生成info.json
        first_img = cv2.imread(str(png_files[0]))
        height, width = first_img.shape[:2]
        info = {
            "width": int(width),
            "height": int(height),
            "scene_id": self.scene_name
        }
        with open(self.output_dir / "info.json", "w") as f:
            json.dump(info, f, indent=2)

        # 7. 生成eepose.npy
        oi2_data = OakInk2__Dataset(
            dataset_prefix=str(self.raw_data_root),
            return_instantiated=True,
            anno_offset='anno_preview',
            obj_offset='object_raw',
            affordance_offset="object_affordance",
        )
        seq_key = self.scene_name.replace("++", "/")
        complex_task_data = oi2_data.load_complex_task(seq_key)
        left_pose = complex_task_data["smplx_param"]['left_hand_pose'].cpu().numpy()  # (T, 15, 4)
        right_pose = complex_task_data["smplx_param"]['right_hand_pose'].cpu().numpy()  # (T, 15, 4)
        left_pose_idx = [1,4,7,10,13] # index, middle, pinky, ring, thumb
        right_pose_idx = [1,4,7,10,13]
        left_quat = left_pose[:, left_pose_idx, :]  # (T, 5, 4)
        right_quat = right_pose[:, right_pose_idx, :]  # (T, 5, 4)
        left_xyz = left_hand_7[:, :5, :]  # (T, 5, 3)
        right_xyz = right_hand_7[:, :5, :]  # (T, 5, 3)
        
        # 对齐帧数
        min_len = min(left_quat.shape[0], left_xyz.shape[0], right_quat.shape[0], right_xyz.shape[0])
        left_quat = left_quat[:min_len]
        right_quat = right_quat[:min_len]
        left_xyz = left_xyz[:min_len]
        right_xyz = right_xyz[:min_len]

        left_eepose = np.concatenate([left_xyz, left_quat], axis=-1)  # (min_len, 5, 7)
        right_eepose = np.concatenate([right_xyz, right_quat], axis=-1)  # (min_len, 5, 7)
        eepose = np.concatenate([left_eepose, right_eepose], axis=1)  # (min_len, 10, 7)
        np.save(self.output_dir / "eepose.npy", eepose)

        print(f"已保存: {video_out_path}, depth.npy, info.json, eepose.npy 到 {self.output_dir}")

        


# 功能函数，将masks解析为frame_id
def extract_frame_id_from_stem(stem):
    # 纯数字直接返回
    if stem.isdigit():
        return int(stem)
    # 匹配 seg_egocentric_数字_*
    m = re.match(r"seg_egocentric_(\d+)_", stem)
    if m:
        return int(m.group(1))
    return None

# 功能函数，将lidar下的3d坐标转化成像素坐标
def project_points(points_3d, K, R):
    """
    points_3d: (N, 3) 世界坐标
    K: (3, 3) 内参
    R: (3, 3) 外参旋转
    T: (3,)   外参平移
    返回: (N, 2) 像素坐标
    """
    # 世界坐标 -> 相机坐标
    # points_cam = (R @ points_3d.T + T.reshape(3,1)).T  # (N, 3)
    # 相机坐标 -> 像素坐标
    points_proj = (K @ points_3d.T).T  # (N, 3)
    points_proj = points_proj[:, :2] / points_proj[:, 2:3]
    return points_proj



if __name__ == "__main__":
    config = {
        "raw_data_root": "/limx_jeff/tos/limx_mani_data/raw_data/OakInk-v2/",
        "scene_name": "scene_01__A001++seq__235ac519d522ceb4c947__2023-04-27-20-30-50",
        "output_dir": "/limx_jeff/tos/users/Jarvee/test_oakink2_data/output_dir/can_0",
        # "anns_dir": "/data/limx_mani_data/anns/oakink2/train/can_0"
        "anns_dir": "/limx_jeff/tos/users/Jarvee/test_oakink2_data/anns/oakink2/train/can_0"

    }
    converter = OakInk2Converter(config)
    converter.convert()