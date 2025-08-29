import os
from pathlib import Path
from tqdm import tqdm
from dataset import OakInk2Converter  # 确保你的类文件名为 oakink_dataset.py

"""
    Oakink2 批量处理脚本: 
        读取当前results/joint_3d/ 下的所有场景,进行转换,输出到指定目录.
        若缺少mask和depth或某个相机下的3dpoints缺失,会直接跳过,

"""

RAW_DATA_ROOT = "/limx_jeff/tos/limx_mani_data/raw_data/OakInk-v2/"
JOINT3D_ROOT = Path(RAW_DATA_ROOT) / "results/joint_3d"
OUTPUT_BASE = "/limx_jeff/tos/limx_mani_data/media/OakInk2/output_dir"
ANNS_BASE = "/limx_jeff/tos/limx_mani_data/anns/oakink2"

def main():
    # 1. 获取所有scene_name
    scene_dirs = [d for d in JOINT3D_ROOT.iterdir() if d.is_dir()]
    scene_names = [d.name for d in scene_dirs]
    print(f"共找到 {len(scene_names)} 个scene")

    for idx, scene_name in enumerate(tqdm(scene_names, desc="批量转换场景", dynamic_ncols=True)):
        can_id = f"can_{idx}_{scene_name}"
        output_dir = Path(OUTPUT_BASE) / can_id
        anns_dir = Path(ANNS_BASE) / can_id
        config = {
            "raw_data_root": RAW_DATA_ROOT,
            "scene_name": scene_name,
            "output_dir": str(output_dir),
            "anns_dir": str(anns_dir)
        }
        print(f"\n处理场景: {scene_name} -> can_id: {can_id}")
        converter = OakInk2Converter(config)
        try:
            converter.convert()
        except Exception as e:
            print(f"场景 {scene_name} 处理失败: {e}")

if __name__ == "__main__":
    main()