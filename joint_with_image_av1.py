import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import argparse
import subprocess
import ast

"""
    本脚本用来将egocentric下的手部关键点可视化投影到mp4上,并编码为AV1视频
"""

def check_ffmpeg_availability():
    """检查ffmpeg是否可用以及支持的编码器"""
    try:
        result = subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            return False, []
        result = subprocess.run(['ffmpeg', '-encoders'], capture_output=True, text=True, timeout=10)
        available_encoders = []
        if 'libaom-av1' in result.stdout:
            available_encoders.append('libaom-av1')
        if 'libsvtav1' in result.stdout:
            available_encoders.append('libsvtav1')
        return True, available_encoders
    except Exception:
        return False, []

def get_video_codec():
    """获取可用的视频编码器"""
    codecs = [
        ('mp4v', cv2.VideoWriter_fourcc(*'mp4v')),
        ('XVID', cv2.VideoWriter_fourcc(*'XVID')),
        ('MJPG', cv2.VideoWriter_fourcc(*'MJPG')),
        ('X264', cv2.VideoWriter_fourcc(*'X264')),
    ]
    for codec_name, fourcc in codecs:
        temp_path = '/tmp/test_codec.mp4'
        test_writer = cv2.VideoWriter(temp_path, fourcc, 30, (640, 480))
        if test_writer.isOpened():
            test_writer.release()
            if os.path.exists(temp_path):
                os.remove(temp_path)
            return fourcc, codec_name
        test_writer.release()
    return cv2.VideoWriter_fourcc(*'mp4v'), 'mp4v'

def convert_to_av1_with_ffmpeg(input_video_path, output_video_path, fps=30, crf=30):
    ffmpeg_available, available_encoders = check_ffmpeg_availability()
    if not ffmpeg_available or not available_encoders:
        print("⚠️  ffmpeg不可用或无AV1编码器，保留原始编码")
        return False, "ffmpeg不可用"
    encoder = 'libsvtav1' if 'libsvtav1' in available_encoders else 'libaom-av1'
    encoder_params = ['-preset', '6'] if encoder == 'libsvtav1' else ['-cpu-used', '4']
    cmd = [
        'ffmpeg', '-y', '-i', str(input_video_path),
        '-c:v', encoder, '-crf', str(crf), '-r', str(fps)
    ] + encoder_params + [str(output_video_path)]
    print(f"ffmpeg命令: {' '.join(cmd)}")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if result.returncode == 0:
            input_video_path.unlink()
            return True, encoder
        else:
            print(f"ffmpeg转换失败: {result.stderr}")
            return False, result.stderr
    except Exception as e:
        print(f"ffmpeg转换错误: {e}")
        return False, str(e)

def get_color_palette(num_objects):
    base_colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (255, 165, 0), (128, 0, 128),
        (255, 192, 203), (0, 128, 0), (255, 20, 147), (70, 130, 180),
        (255, 140, 0), (154, 205, 50), (220, 20, 60)
    ]
    while len(base_colors) < num_objects:
        base_colors.append(tuple(np.random.randint(50, 256, 3)))
    return base_colors[:num_objects]

def draw_hand_joints(img, joints, color, radius=4, thickness=-1):
    for x, y in joints:
        if x > 0 and y > 0:
            cv2.circle(img, (int(x), int(y)), radius, color, thickness)
    return img

def main():
    parser = argparse.ArgumentParser(description='将egocentric下的手部关键点可视化并编码为AV1视频')
    parser.add_argument('--data_root', type=str, required=True, help='OakInk-v2/data路径')
    parser.add_argument('--results_root', type=str, required=True, help='OakInk-v2/results路径')
    parser.add_argument('--scene_name', type=str, required=True, help='场景名称')
    parser.add_argument('--output_dir', type=str, default='./output_joint_videos', help='输出视频目录')
    parser.add_argument('--fps', type=int, default=30, help='视频帧率')
    parser.add_argument('--crf', type=int, default=30, help='AV1质量参数')
    args = parser.parse_args()

    cam_def = {
        '104422070088': 'allocentric_left',
        '104422070904': 'allocentric_right',
        '104422070969': 'egocentric',
        '104422071041': 'allocentric_top'
    }
    cam_name = 'egocentric'
    cam_id = [k for k, v in cam_def.items() if v == cam_name][0]

    scene_data_path = Path(args.data_root) / args.scene_name / cam_id
    joint_file = Path(args.results_root) / 'joint' / args.scene_name / cam_name / 'hands_joints.txt'
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_video_path = output_dir / f"{args.scene_name}_{cam_name}_joint_temp.mp4"
    final_video_path = output_dir / f"{args.scene_name}_{cam_name}_joint_av1.mp4"

    # 读取所有png文件
    png_files = sorted([f for f in scene_data_path.glob('*.png')])
    if not png_files:
        print(f"未找到图片: {scene_data_path}")
        return

    # 读取joint文件
    if not joint_file.exists():
        print(f" 未找到joint文件: {joint_file}")
        return
    all_joints = []
    frame = []
    with open(joint_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                # 用np.fromstring兼容 [x y] 或 x y 格式
                point = np.fromstring(line.replace('[','').replace(']',''), sep=' ')
                frame.append(point)
                if len(frame) == 30:
                    all_joints.append(np.array(frame))
                    frame = []
            except Exception as e:
                print(f" 解析hand_joints.txt出错: {e}")
                return
    if frame:
        print(" 文件结尾剩余关键点未满30，已忽略。")
    all_joints = np.stack(all_joints)  # shape: (num_frames, 30, 2)

    # 读取第一帧确定尺寸
    first_img = cv2.imread(str(png_files[0]))
    height, width = first_img.shape[:2]
    fourcc, codec_name = get_video_codec()
    out = cv2.VideoWriter(str(temp_video_path), fourcc, args.fps, (width, height))
    if not out.isOpened():
        print("无法创建视频写入器")
        return

    # 颜色分配
    colors = get_color_palette(2)
    print(f"右手颜色: {colors[0]}, 左手颜色: {colors[1]}")

    num_frames = all_joints.shape[0]
    # 对齐帧数
    min_len = min(len(png_files), num_frames)
    print(f"共{min_len}帧，将进行可视化...")

    pbar = tqdm(range(min_len), desc="可视化关键点", ncols=200)
    for idx in pbar:
        img = cv2.imread(str(png_files[idx]))
        joints = all_joints[idx]  # joints shape: (30, 2)
        # print(f"joints shape : {joints.shape}")
        left_hand = joints[:15]
        left_fingertip_indices = [ 1,2 , 4, 7, 10, 13]
        left_fingertips = left_hand[left_fingertip_indices]

        right_hand = joints[15:]
        right_fingertip_indices = [0, 1,2,  4,5,   7,8,    10,11,  13,14]
        right_fingertips = right_hand[right_fingertip_indices]

        # # 1. 画未来10帧的轨迹点
        # for future_step in range(1, 11):
        #     future_idx = idx + future_step
        #     if future_idx >= min_len:
        #         break
        #     future_joints = all_joints[future_idx]
        #     future_left = future_joints[:14][left_fingertip_indices]
        #     future_right = future_joints[14:][right_fingertip_indices]
        #     # 颜色渐变：线性插值到白色
        #     alpha = 1 - future_step / 11  # 1~0.09
        #     left_color = tuple([int(c * alpha + 255 * (1 - alpha)) for c in colors[0]])
        #     right_color = tuple([int(c * alpha + 255 * (1 - alpha)) for c in colors[1]])
        #     img = draw_hand_joints(img, future_left, left_color, radius=2, thickness=-1)
        #     img = draw_hand_joints(img, future_right, right_color, radius=2, thickness=-1)

        # 2. 画当前帧的关键点
        img = draw_hand_joints(img, left_fingertips, colors[0], radius=4, thickness=-1)
        img = draw_hand_joints(img, right_fingertips, colors[1], radius=4, thickness=-1)
        out.write(img)
    out.release()
    print(f" 临时视频生成完成: {temp_video_path}")

    # ffmpeg转AV1
    print(" 使用ffmpeg转AV1编码...")
    success, encoder = convert_to_av1_with_ffmpeg(temp_video_path, final_video_path, args.fps, args.crf)
    if success:
        print(f" AV1视频生成完成: {final_video_path}")
    else:
        print(f" AV1转换失败，保留原始mp4: {temp_video_path}")

if __name__ == "__main__":
    main()

"""
用法示例:
python joint_with_image_av1.py \
    --data_root /limx_jeff/tos/limx_mani_data/raw_data/OakInk-v2/data \
    --results_root /limx_jeff/tos/limx_mani_data/raw_data/OakInk-v2/results \
    --scene_name scene_02__A004++seq__a434fa715015ec6ad1e7__2023-04-28-19-37-32 \
    --output_dir ./output_joint_videos \
    --fps 30 \
    --crf 30
"""