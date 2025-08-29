import os
import cv2
import numpy as np
from pathlib import Path
import argparse
from collections import defaultdict
import json
from tqdm import tqdm
import subprocess
import shutil

"""
    将一个指定的scene下的raw_video和mask文件转换为视频，并将mask以不同颜色叠加到原图上

"""


def get_color_palette(num_objects):
    """生成不同物体的颜色调色板"""
    colors = [
        (255, 0, 0),    # 红色
        (0, 255, 0),    # 绿色
        (0, 0, 255),    # 蓝色
        (255, 255, 0),  # 黄色
        (255, 0, 255),  # 洋红色
        (0, 255, 255),  # 青色
        (255, 165, 0),  # 橙色
        (128, 0, 128),  # 紫色
        (255, 192, 203), # 粉色
        (0, 128, 0),    # 深绿色
        (255, 20, 147), # 深粉色
        (70, 130, 180), # 钢蓝色
        (255, 140, 0),  # 深橙色
        (154, 205, 50), # 黄绿色
        (220, 20, 60),  # 深红色
    ]
    
    # 如果物体数量超过预设颜色，生成随机颜色
    while len(colors) < num_objects:
        colors.append((
            np.random.randint(50, 256),   # 避免太暗的颜色
            np.random.randint(50, 256),
            np.random.randint(50, 256)
        ))
    
    return colors[:num_objects]

def load_and_overlay_masks(original_img, mask_paths, object_names, colors, alpha=0.5, debug=False):
    """将多个mask以不同颜色和透明度叠加到原图上"""
    result_img = original_img.copy().astype(np.float32)
    masks_applied = 0
    
    for i, (mask_path, obj_name, color) in enumerate(zip(mask_paths, object_names, colors)):
        if mask_path is not None and os.path.exists(mask_path):
            # 读取mask（黑色背景，白色目标物体）
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                # 检查mask尺寸是否与原图匹配
                if mask.shape[:2] != original_img.shape[:2]:
                    # 调整mask尺寸以匹配原图
                    mask = cv2.resize(mask, (original_img.shape[1], original_img.shape[0]))
                
                # 白色像素（值255或接近255）为目标物体
                # 创建二值mask：白色区域为True，黑色区域为False
                binary_mask = mask > 200  # 阈值可以调整，处理可能的噪声
                
                # 检查是否有目标像素
                target_pixels = np.sum(binary_mask)
                
                if target_pixels > 0:
                    # 创建彩色overlay
                    colored_overlay = np.zeros_like(result_img)
                    colored_overlay[binary_mask] = color
                    
                    # 创建alpha mask
                    alpha_mask = binary_mask.astype(np.float32) * alpha
                    alpha_mask = np.expand_dims(alpha_mask, axis=2)
                    
                    # 叠加到结果图像：原图 * (1-alpha) + 彩色mask * alpha
                    result_img = result_img * (1 - alpha_mask) + colored_overlay * alpha_mask
                    
                    masks_applied += 1
                    
                    if debug:
                        print(f"          已应用mask {obj_name}，透明度: {alpha}, 像素数: {target_pixels}")
    
    return result_img.astype(np.uint8), masks_applied

def get_frame_number(filename):
    """从文件名中提取帧号"""
    try:
        # 假设文件名格式为 frame_XXXXXX.png 或者 XXXXXX.png
        name = Path(filename).stem
        if 'frame_' in name:
            return int(name.split('_')[-1])
        else:
            return int(name)
    except:
        return 0

def check_ffmpeg_availability():
    """检查ffmpeg是否可用以及支持的编码器"""
    try:
        # 检查ffmpeg是否安装
        result = subprocess.run(['ffmpeg', '-version'], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            return False, []
        
        # 检查可用的编码器
        result = subprocess.run(['ffmpeg', '-encoders'], 
                              capture_output=True, text=True, timeout=10)
        
        available_encoders = []
        if 'libaom-av1' in result.stdout:
            available_encoders.append('libaom-av1')
        if 'libsvtav1' in result.stdout:
            available_encoders.append('libsvtav1')
        if 'libx264' in result.stdout:
            available_encoders.append('libx264')
        if 'libx265' in result.stdout:
            available_encoders.append('libx265')
            
        return True, available_encoders
        
    except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
        return False, []

def get_video_codec():
    """获取可用的视频编码器"""
    # 尝试不同的编码器，按优先级排序
    codecs = [
        ('mp4v', cv2.VideoWriter_fourcc(*'mp4v')),  # MPEG-4
        ('XVID', cv2.VideoWriter_fourcc(*'XVID')),  # Xvid
        ('MJPG', cv2.VideoWriter_fourcc(*'MJPG')),  # Motion JPEG
        ('X264', cv2.VideoWriter_fourcc(*'X264')),  # H.264
    ]
    
    for codec_name, fourcc in codecs:
        # 创建临时视频写入器测试编码器
        temp_path = '/tmp/test_codec.mp4'
        test_writer = cv2.VideoWriter(temp_path, fourcc, 30, (640, 480))
        if test_writer.isOpened():
            test_writer.release()
            # 清理临时文件
            if os.path.exists(temp_path):
                os.remove(temp_path)
            print(f"    使用OpenCV编码器: {codec_name}")
            return fourcc, codec_name
        test_writer.release()
    
    # 如果都不可用，使用默认编码器
    print("    警告: 使用默认编码器")
    return cv2.VideoWriter_fourcc(*'mp4v'), 'mp4v'

def convert_to_av1_with_ffmpeg(input_video_path, output_video_path, fps=30, crf=30):
    """使用ffmpeg将视频转换为AV1编码"""
    
    # 检查ffmpeg是否可用
    ffmpeg_available, available_encoders = check_ffmpeg_availability()
    
    if not ffmpeg_available:
        print(f"    ⚠️  ffmpeg不可用，保持原始编码")
        return False, "ffmpeg不可用"
    
    if not available_encoders:
        print(f"    ⚠️  未找到支持的编码器，保持原始编码")
        return False, "无可用编码器"
    
    # 选择最佳的AV1编码器
    encoder = None
    if 'libsvtav1' in available_encoders:
        encoder = 'libsvtav1'  # SVT-AV1，速度较快
        encoder_params = ['-preset', '6']  # 平衡速度和质量
    elif 'libaom-av1' in available_encoders:
        encoder = 'libaom-av1'  # AOM AV1，质量较好但较慢
        encoder_params = ['-cpu-used', '4']  # 平衡速度和质量
    else:
        # 降级到H.264/H.265
        if 'libx264' in available_encoders:
            encoder = 'libx264'
            encoder_params = ['-preset', 'medium']
        elif 'libx265' in available_encoders:
            encoder = 'libx265'
            encoder_params = ['-preset', 'medium']
        else:
            return False, "无可用编码器"
    
    print(f"    🎬 使用ffmpeg编码器: {encoder}")
    
    try:
        # 构建ffmpeg命令
        cmd = [
            'ffmpeg',
            '-y',  # 覆盖输出文件
            '-i', str(input_video_path),  # 输入文件
            '-c:v', encoder,  # 视频编码器
            '-crf', str(crf),  # 质量参数 (lower = better quality)
            '-r', str(fps),  # 帧率
        ]
        
        # 添加编码器特定参数
        cmd.extend(encoder_params)
        
        # 添加输出文件
        cmd.append(str(output_video_path))
        
        print(f"    ⚙️  ffmpeg命令: {' '.join(cmd)}")
        
        # 执行转换
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)  # 10分钟超时
        
        if result.returncode == 0:
            print(f"    ✅ AV1转换成功")
            
            # 获取文件大小比较
            original_size = input_video_path.stat().st_size / (1024 * 1024)
            converted_size = output_video_path.stat().st_size / (1024 * 1024)
            compression_ratio = (1 - converted_size / original_size) * 100
            
            print(f"    📊 文件大小: {original_size:.2f}MB -> {converted_size:.2f}MB ({compression_ratio:.1f}% 压缩)")
            
            # 删除原始文件
            input_video_path.unlink()
            
            return True, encoder
        else:
            print(f"    ❌ ffmpeg转换失败: {result.stderr}")
            return False, result.stderr
            
    except subprocess.TimeoutExpired:
        print(f"    ❌ ffmpeg转换超时")
        return False, "转换超时"
    except Exception as e:
        print(f"    ❌ ffmpeg转换错误: {e}")
        return False, str(e)

def process_single_scene(data_root, results_root, scene_name, output_dir, cam_def, fps=30, alpha=0.6, use_ffmpeg=True, crf=30):
    """处理单个场景的所有四个视角"""
    
    # 相机ID到名称的映射
    cam_id_to_name = cam_def
    cam_name_to_id = {v: k for k, v in cam_def.items()}
    
    scene_data_path = Path(data_root) / scene_name
    scene_mask_path = Path(results_root) / 'masks' / scene_name
    
    print(f"\n{'='*80}")
    print(f"🎬 处理场景: {scene_name}")
    print(f"📂 数据路径: {scene_data_path}")
    print(f"📂 Mask路径: {scene_mask_path}")
    if use_ffmpeg:
        print(f"🔧 使用ffmpeg进行AV1编码 (CRF={crf})")
    print(f"{'='*80}")
    
    # 检查场景目录是否存在
    if not scene_data_path.exists():
        print(f"❌ 错误: 场景数据目录不存在 {scene_data_path}")
        return False
        
    if not scene_mask_path.exists():
        print(f"❌ 错误: 场景mask目录不存在 {scene_mask_path}")
        return False
    
    # 处理所有四个视角
    all_cameras = ['allocentric_left', 'allocentric_right', 'egocentric', 'allocentric_top']
    scene_success = True
    
    for cam_idx, cam_name in enumerate(all_cameras, 1):
        print(f"\n[{cam_idx}/4] 🎥 处理视角: {cam_name}")
        
        cam_id = cam_name_to_id[cam_name]
        
        # 原图路径
        original_img_dir = scene_data_path / cam_id
        if not original_img_dir.exists():
            print(f"    ❌ 警告: 原图目录不存在 {original_img_dir}")
            scene_success = False
            continue
            
        # mask路径
        mask_base_dir = scene_mask_path / cam_name
        if not mask_base_dir.exists():
            print(f"    ❌ 警告: mask目录不存在 {mask_base_dir}")
            scene_success = False
            continue
        
        # 获取所有物体文件夹
        object_dirs = [d for d in mask_base_dir.iterdir() if d.is_dir()]
        object_names = [d.name for d in object_dirs]
        
        if not object_names:
            print(f"    ❌ 警告: 未找到物体mask文件夹")
            scene_success = False
            continue
            
        print(f"    📁 找到物体 ({len(object_names)}个): {object_names}")
        
        # 生成颜色调色板
        colors = get_color_palette(len(object_names))
        
        # 打印颜色分配
        print(f"    🎨 颜色分配:")
        for obj_name, color in zip(object_names, colors):
            print(f"        {obj_name}: RGB{color}")
        
        # 获取所有原图文件
        original_files = sorted([f for f in original_img_dir.glob('*.png')])
        if not original_files:
            print(f"    ❌ 警告: 未找到原图文件")
            scene_success = False
            continue
        
        # 按帧号排序
        original_files.sort(key=lambda x: get_frame_number(x.name))
        
        print(f"    📊 找到原图文件: {len(original_files)} 帧")
        print(f"    📄 原图文件示例: {original_files[0].name}")

        # 准备输出视频路径
        if use_ffmpeg:
            temp_video_path = Path(output_dir) / f"{scene_name}_{cam_name}_temp.mp4"
            final_video_path = Path(output_dir) / f"{scene_name}_{cam_name}_with_masks_av1.mp4"
        else:
            temp_video_path = Path(output_dir) / f"{scene_name}_{cam_name}_with_masks.mp4"
            final_video_path = temp_video_path
        
        temp_video_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 读取第一帧确定视频尺寸
        first_frame = cv2.imread(str(original_files[0]))
        if first_frame is None:
            print(f"    ❌ 错误: 无法读取第一帧 {original_files[0]}")
            scene_success = False
            continue
            
        height, width = first_frame.shape[:2]
        print(f"    📐 图像尺寸: {width}x{height}")
        
        # 获取可用的视频编码器
        fourcc, codec_name = get_video_codec()
        out = cv2.VideoWriter(str(temp_video_path), fourcc, fps, (width, height))
        
        if not out.isOpened():
            print(f"    ❌ 错误: 无法创建视频写入器")
            scene_success = False
            continue
        
        print(f"    🎬 开始生成临时视频: {temp_video_path.name}")
        print(f"    ⚙️  视频参数: {fps}fps, 透明度{alpha}, 临时编码器{codec_name}")
        
        # 处理每一帧 - 使用tqdm显示进度
        successful_frames = 0
        total_masks_applied = 0
        
        # 创建进度条
        pbar = tqdm(
            original_files, 
            desc=f"    🎥 生成{cam_name}视频", 
            unit="帧",
            ncols=100,
            bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
        )
        
        for frame_idx, original_file in enumerate(pbar):
            frame_num = get_frame_number(original_file.name)
            
            # 读取原图
            original_img = cv2.imread(str(original_file))
            if original_img is None:
                continue
            
            # 收集当前帧的所有mask
            mask_paths = []
            for obj_name in object_names:
                # 查找对应帧的mask文件
                obj_mask_dir = mask_base_dir / obj_name
                
                # 根据实际文件名格式查找
                possible_names = [
                    f"seg_{cam_name}_{frame_num}_{obj_name}.png",  # 主要格式
                    f"seg_{cam_name}_{frame_num:02d}_{obj_name}.png",  # 两位数
                    f"seg_{cam_name}_{frame_num:03d}_{obj_name}.png",  # 三位数
                    f"seg_{cam_name}_{frame_num:04d}_{obj_name}.png",  # 四位数
                    f"seg_{cam_name}_{frame_num:06d}_{obj_name}.png",  # 六位数
                ]
                
                mask_path = None
                for name in possible_names:
                    potential_path = obj_mask_dir / name
                    if potential_path.exists():
                        mask_path = str(potential_path)
                        break
                
                mask_paths.append(mask_path)
            
            # 叠加mask到原图
            result_frame, masks_applied = load_and_overlay_masks(
                original_img, mask_paths, object_names, colors, alpha
            )
            
            # 写入视频帧
            out.write(result_frame)
            successful_frames += 1
            total_masks_applied += masks_applied
            
            # 更新进度条描述信息
            avg_masks = total_masks_applied / (frame_idx + 1) if frame_idx >= 0 else 0
            pbar.set_postfix({
                '成功帧': f"{successful_frames}/{len(original_files)}",
                '平均mask': f"{avg_masks:.1f}"
            })
        
        # 关闭进度条
        pbar.close()
        
        # 释放视频写入器
        out.release()
        
        # 统计信息
        avg_masks = total_masks_applied / successful_frames if successful_frames > 0 else 0
        print(f"    ✅ 临时视频生成完成!")
        print(f"    📈 统计信息:")
        print(f"        - 成功帧数: {successful_frames}/{len(original_files)}")
        print(f"        - 总应用mask数: {total_masks_applied}")
        print(f"        - 平均每帧mask数: {avg_masks:.1f}")
        
        # 使用ffmpeg转换为AV1
        if use_ffmpeg:
            print(f"    🔄 开始AV1转换...")
            success, encoder_info = convert_to_av1_with_ffmpeg(temp_video_path, final_video_path, fps, crf)
            
            if success:
                print(f"    ✅ 最终视频生成完成! (编码器: {encoder_info})")
                print(f"        - 输出文件: {final_video_path}")
            else:
                print(f"    ⚠️  AV1转换失败，保留原始文件: {temp_video_path}")
                print(f"        - 错误信息: {encoder_info}")
                final_video_path = temp_video_path
        else:
            print(f"        - 输出文件: {final_video_path}")
    
    return scene_success

def main():
    parser = argparse.ArgumentParser(description='生成带有物体mask的视频文件 - ffmpeg AV1编码版本')
    parser.add_argument('--data_root', type=str, required=True, help='OakInk-v2/data路径')
    parser.add_argument('--results_root', type=str, required=True, help='OakInk-v2/results路径')
    parser.add_argument('--scene_name', type=str, help='特定场景名称，如果不指定则处理所有场景')
    parser.add_argument('--output_dir', type=str, default='./output_videos_av1', help='输出视频目录')
    parser.add_argument('--fps', type=int, default=30, help='视频帧率')
    parser.add_argument('--alpha', type=float, default=0.6, help='mask透明度 (0-1)')
    parser.add_argument('--use_ffmpeg', action='store_true', default=True, help='使用ffmpeg进行AV1编码')
    parser.add_argument('--no_ffmpeg', action='store_true', help='不使用ffmpeg，仅使用OpenCV')
    parser.add_argument('--crf', type=int, default=30, help='AV1质量参数 (0-63, 越低质量越好)')
    
    args = parser.parse_args()
    
    # 处理ffmpeg参数
    if args.no_ffmpeg:
        args.use_ffmpeg = False
    
    # 相机定义
    cam_def = {
        '104422070088': 'allocentric_left',
        '104422070904': 'allocentric_right', 
        '104422070969': 'egocentric',
        '104422071041': 'allocentric_top'
    }
    
    data_root = Path(args.data_root)
    results_root = Path(args.results_root)
    
    print(f"🚀 开始处理 OakInk-v2 数据集")
    print(f"📂 数据根目录: {data_root}")
    print(f"📂 结果目录: {results_root}")
    print(f"📂 输出目录: {args.output_dir}")
    print(f"⚙️  参数: FPS={args.fps}, Alpha={args.alpha}")
    
    if args.use_ffmpeg:
        print(f"🎬 编码方式: ffmpeg AV1 (CRF={args.crf})")
        # 检查ffmpeg可用性
        ffmpeg_available, available_encoders = check_ffmpeg_availability()
        if ffmpeg_available:
            print(f"✅ ffmpeg可用，支持的编码器: {available_encoders}")
        else:
            print(f"❌ ffmpeg不可用，将回退到OpenCV编码")
            args.use_ffmpeg = False
    else:
        print(f"🎬 编码方式: OpenCV")
    
    if args.scene_name:
        # 处理指定场景的所有四个视角
        print(f"\n🎯 处理指定场景: {args.scene_name}")
        success = process_single_scene(data_root, results_root, args.scene_name, args.output_dir, cam_def, args.fps, args.alpha, args.use_ffmpeg, args.crf)
        if success:
            print(f"✅ 场景 {args.scene_name} 的所有视角处理完成!")
            if args.use_ffmpeg:
                print(f"📺 AV1视频可在VSCode中直接查看")
        else:
            print(f"❌ 场景 {args.scene_name} 处理过程中出现问题")
    else:
        # 处理所有场景，每个场景生成四个视角的视频
        scene_dirs = [d for d in data_root.iterdir() if d.is_dir()]
        print(f"\n🎯 处理所有场景 (共{len(scene_dirs)}个)")
        
        successful_scenes = 0
        failed_scenes = []
        
        # 使用外层进度条显示场景处理进度
        scene_pbar = tqdm(
            scene_dirs, 
            desc="🏗️  处理场景", 
            unit="场景",
            ncols=120,
            position=0
        )
        
        for scene_idx, scene_dir in enumerate(scene_pbar):
            scene_name = scene_dir.name
            scene_pbar.set_description(f"🏗️  处理场景 [{scene_idx+1}/{len(scene_dirs)}]")
            scene_pbar.set_postfix({'当前': scene_name[:50] + ('...' if len(scene_name) > 50 else '')})
            
            try:
                success = process_single_scene(data_root, results_root, scene_name, args.output_dir, cam_def, args.fps, args.alpha, args.use_ffmpeg, args.crf)
                if success:
                    successful_scenes += 1
                else:
                    failed_scenes.append(scene_name)
            except Exception as e:
                print(f"❌ 处理场景 {scene_name} 时出错: {e}")
                failed_scenes.append(scene_name)
                continue
        
        scene_pbar.close()
        
        # 最终统计
        print(f"\n📊 处理完成统计:")
        print(f"✅ 成功处理的场景: {successful_scenes}/{len(scene_dirs)}")
        print(f"❌ 失败的场景: {len(failed_scenes)}")
        if failed_scenes:
            print(f"失败场景列表: {failed_scenes[:5]}{'...' if len(failed_scenes) > 5 else ''}")
    
    print(f"\n🎉 所有处理完成！")
    print(f"📂 输出目录: {args.output_dir}")
    if args.use_ffmpeg:
        print(f"📺 视频格式: AV1编码MP4 (VSCode兼容)")

if __name__ == "__main__":
    main()

"""
# 处理单个场景的所有四个视角 (ffmpeg AV1编码)
python mask2image_mp4_av1.py \
    --data_root /limx_jeff/tos/limx_mani_data/raw_data/OakInk-v2/data \
    --results_root /limx_jeff/tos/limx_mani_data/raw_data/OakInk-v2/results \
    --scene_name "scene_01__A001++seq__5ad66440a8b11dd306f3__2023-04-27-19-41-45" \
    --output_dir /root/data/OakInk2/Data_wash/av1_output_videos \
    --alpha 0.6 \
    --fps 30 \
    --crf 30

# 处理所有场景，使用高质量AV1编码
python mask2image_mp4_av1.py \
    --data_root /limx_jeff/tos/limx_mani_data/raw_data/OakInk-v2/data \
    --results_root /limx_jeff/tos/limx_mani_data/raw_data/OakInk-v2/results \
    --output_dir /root/data/OakInk2/Data_wash/av1_output_videos \
    --alpha 0.6 \
    --fps 30 \
    --crf 25


"""