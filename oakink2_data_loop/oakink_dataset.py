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
# from traj_2d import Traj2DEncoder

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
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        if not out.isOpened():
            raise RuntimeError("VideoWriter 打开失败，H.264 编码器不可用，请检查 ffmpeg/libx264 安装！")
        for f in tqdm(png_files, desc="Encoding video"):
            img = cv2.imread(str(f))
            out.write(img)
        out.release()

    def save_frameid_rawid_map_from_data(self):
        """
        按 data/scene_xxx/104422070969 下 png 顺序生成 frame_id <-> raw_id 的映射，
        并保存到 anns_dir/frameid_rawid_map.json
        """
        img_dir = self.data_root / self.scene_name / self.cam_id
        png_files = sorted(img_dir.glob("*.png"), key=lambda x: int(x.stem))
        frameid2rawid = {i: f.stem for i, f in enumerate(png_files)}
        rawid2frameid = {f.stem: i for i, f in enumerate(png_files)}
        out_map_path = self.anns_dir / "frameid_rawid_map.json"
        with open(out_map_path, "w") as f:
            json.dump({
                "frameid2rawid": frameid2rawid,
                "rawid2frameid": rawid2frameid
            }, f, indent=2)
        print(f"已保存 frameid-rawid 映射到 {out_map_path}")
        return frameid2rawid, rawid2frameid, out_map_path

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

    def save_task_text_annotations(self):
        """
        解析desc_info，生成任务文本标注，保存为anns_dir/text_oakink2.json
        """
        desc_info_path = self.raw_data_root / "program" / "desc_info" / f"{self.scene_name}.json"
        img_dir = self.data_root / self.scene_name / self.cam_id
        video_path = img_dir / "rgb.mp4"
        out_text_json_path = self.anns_dir / "text_oakink2.json"

        # 读取desc_info
        with open(desc_info_path, 'r') as f:
            desc_info = json.load(f)

        # 读取图片宽高
        png_files = sorted(img_dir.glob('*.png'))
        first_img = cv2.imread(str(png_files[0]))
        height, width = first_img.shape[:2]

        annotation = []
        for k, v in desc_info.items():
            # 解析帧区间
            m = re.match(r"\((None|\(\d+, \d+\)), \(?(\d+), (\d+)\)?\)", k)
            if m:
                start = int(m.group(2))
                end = int(m.group(3))
            else:
                nums = re.findall(r"\d+", k)
                if len(nums) == 2:
                    start, end = map(int, nums)
                else:
                    continue
            # 组装annotation
            ann = {
                "path": str(video_path),
                "start_frame_id": start,
                "end_frame_id": end,
                "method_name": "oakink2 raw",
                "width": width,
                "height": height,
                "text": v.get("seg_desc", ""),
                "expanded_text": v.get("expanded_text", []),
                "high_level_instruction": v.get("high_level_instruction", "")
            }
            annotation.append(ann)

        text_json = {
            "date": int(datetime.datetime.now().strftime("%Y%m%d")),
            "description": "oakink2 raw",
            "version": "v1",
            "annotation": annotation
        }
        with open(out_text_json_path, "w") as f:
            json.dump(text_json, f, indent=2, ensure_ascii=False)
        print(f"已保存任务文本标注到 {out_text_json_path}")

    def save_bbox2d_annotations(self, mask_root):

        # 路径配置
        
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
        out_bbox2d_json_path = self.anns_dir / "bbox2d_rgb_oakink2.json"
        with open(out_bbox2d_json_path, "w") as f:
            json.dump(bbox2d_json, f, indent=2, ensure_ascii=False)
        print(f"已保存2D bbox标注到 {out_bbox2d_json_path}")
        

    def save_traj_annotations(self, frameid2rawid, rawid2frameid):

        # 读取raw_id到frame_id的映射

        # print(f"rawid2frameid:{rawid2frameid}")

        # 路径配置
        desc_info_path = self.raw_data_root / "program" / "desc_info" / f"{self.scene_name}.json"
        joint_file_3d = self.results_root / "joint_3d" / self.scene_name / self.cam_name / "hands_joints.txt"
        img_dir = self.data_root / self.scene_name / self.cam_id
        video_path = img_dir / "rgb.mp4"
        out_traj_json_path = self.anns_dir / "traj2d_rgb_oakink2.json"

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
            raw_ids = [raw_id for raw_id in range(start_rawid, end_rawid+1) if str(raw_id) in rawid2frameid]
            for idx, raw_id in enumerate(raw_ids):
                frame_id = rawid2frameid[str(raw_id)]
                if frame_id >= len(all_joints_3d):
                    continue
                joints3d = all_joints_3d[frame_id]
                points3d = joints3d[all_indices]  # (14, 3)
                # 当前帧内外参
                raw_id_int = int(raw_id)
                K0 = np.array(intr_dict[raw_id_int])
                RT0 = np.array(extr_dict[raw_id_int])  # (4, 4)
                # 当前帧2d
                # points3d_homo = np.concatenate([points3d, np.ones((points3d.shape[0], 1))], axis=1)  # (14, 4)
                # points_cam0 = (RT0 @ points3d_homo.T).T[:, :3]  # (14, 3)
                points_cam0 = points3d # 3d坐标是lidar坐标系下,因此当前帧只需要内参转换即可
                points2d = (K0 @ points_cam0.T).T
                points2d = points2d[:, :2] / points2d[:, 2:3]
                # 未来100帧
                future_trajs = [[] for _ in range(len(all_indices))]
                for future_offset in range(1, 101):
                    if idx + future_offset >= len(raw_ids):
                        break
                    raw_id_f = raw_ids[idx + future_offset]
                    frame_id_f = rawid2frameid[str(raw_id_f)]
                    raw_id_f_int = int(raw_id_f)
                    joints3d_f = all_joints_3d[frame_id_f][all_indices]  # (14, 3)
                    joints3d_f_homo = np.concatenate([joints3d_f, np.ones((joints3d_f.shape[0], 1))], axis=1)  # (14, 4)
                    RT_f = np.array(extr_dict[raw_id_f_int])
                    # 未来帧相机坐标->世界坐标
                    joints3d_world = (np.linalg.inv(RT_f) @ joints3d_f_homo.T).T  # (14, 4)
                    # 世界坐标->当前帧相机坐标
                    joints3d_in_cur = (RT0 @ joints3d_world.T).T[:, :3]  # (14, 3)
                    # 投影到当前帧像素
                    points2d_f = (K0 @ joints3d_in_cur.T).T
                    points2d_f = points2d_f[:, :2] / points2d_f[:, 2:3]
                    for j in range(len(all_indices)):
                        future_trajs[j].append(points2d_f[j].tolist())
                # 组装traj2d
                trajs2d = []
                for i, name in enumerate(class_names):
                    
                    traj = [points2d[i].tolist()] + future_trajs[i]
                    # print(f"traj {name} 长度: {len(traj)}")
                    # print(f"traj{name} :{traj} ")
                    traj = [[round(x, 1), round(y, 1)] for x, y in traj]
                    trajs2d.append({
                        "class_name": name,
                        "traj": traj
                    })
                    
                if trajs2d:  # 只有trajs2d非空才append
                    annotation.append({
                        "path": str(video_path),
                        "frame_id": frame_id,
                        "raw_id": raw_id,
                        "method_name": "oakink2",
                        "width": width,
                        "height": height,
                        "trajs2d": trajs2d
                    })
                    # print(f"annotation: {annotation}")

        traj2d_json = {
            "date": int(datetime.datetime.now().strftime("%Y%m%d")),
            "description": "人手关键点轨迹，oakink2数据集原生",
            "version": "v1",
            "annotation": annotation
        }
        with open(out_traj_json_path, "w") as f:
            json.dump(traj2d_json, f, indent=2, ensure_ascii=False)
        print(f"已保存2D traj标注到 {out_traj_json_path}")

    def convert(self):
        img_dir = self.data_root / self.scene_name / self.cam_id
        depth_dir = self.results_root / "depth" / self.scene_name / self.cam_name
        joint_file_3d = self.results_root / "joint_3d" / self.scene_name / self.cam_name / "hands_joints.txt"
        mask_root = self.results_root / "masks" / self.scene_name / self.cam_name


        # 1. 读取pkl，获得每帧内外参
        with open(self.pkl_path, 'rb') as f:
            data = pickle.load(f)
        intr_dict = data['cam_intr'][self.cam_name]
        extr_dict = data['cam_extr'][self.cam_name]

        frame_keys = sorted(intr_dict.keys())
        print(f"帧数: {len(frame_keys)}")

        ####### 获取文本标注 ####### 
        self.save_task_text_annotations()

        ####### 获取 2D bbox提取并保存 ####### 
        if mask_root.exists():
            self.save_bbox2d_annotations(mask_root) # 执行2D bbox提取并保存
        

        ####### 获取 depth并保存 ####### 
        if depth_dir.exists():
            # 读取所有深度图，保存为depth.npy
            depth_pngs = sorted(depth_dir.glob('*.png'))
            depth_imgs = [cv2.imread(str(f), cv2.IMREAD_UNCHANGED) for f in depth_pngs]
            depth_arr = np.stack(depth_imgs)  # (num_frames, H, W)
            np.save(self.output_dir / "depth.npy", depth_arr)
        
        ####### 获取frameid rawid 的映射 ####### 
        frameid2rawid, rawid2frameid, out_map_path = self.save_frameid_rawid_map_from_data() 

        ####### 获取traj 并保存 ####### 
        self.save_traj_annotations(frameid2rawid, rawid2frameid) #执行 traj提取并保存

        
        

        #### 输出output:  video.mp4,eepose.npy, info.json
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

        left_xyz = np.asarray(left_xyz).astype(np.float32)
        left_quat = np.asarray(left_quat).astype(np.float32)
        right_xyz = np.asarray(right_xyz).astype(np.float32)
        right_quat = np.asarray(right_quat).astype(np.float32)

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
    import cv2
    # print(cv2.getBuildInformation())
    
    config = {
        "raw_data_root": "/limx_jeff/tos/limx_mani_data/raw_data/OakInk-v2/",
        "scene_name": "scene_01__A001++seq__235ac519d522ceb4c947__2023-04-27-20-30-50",
        "output_dir": "/limx_jeff/tos/users/Jarvee/OakInk2/test_dataset_connverted_demo/output_dir/can_0",
       
        "anns_dir": "/limx_jeff/tos/users/Jarvee/OakInk2/test_dataset_connverted_demo/anns/oakink2/train/can_0"

    }
    converter = OakInk2Converter(config)
    converter.convert()