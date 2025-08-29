from pathlib import Path
import argparse

"""
    统计oakink2下的数据集数量
"""

def count_scenes(data_root):
    """统计scene开头的文件夹数量"""
    data_path = Path(data_root)
    
    if not data_path.exists():
        print(f"❌ 路径不存在: {data_path}")
        return
    
    # 统计所有文件夹
    all_dirs = [d for d in data_path.iterdir() if d.is_dir()]
    total_count = len(all_dirs)
    
    # 统计scene开头的文件夹
    scene_count = len([d for d in all_dirs if d.name.startswith('scene')])
    
    print(f"📁 路径: {data_path}")
    print(f"📂 总文件夹数量: {total_count}")
    print(f"🎬 scene开头的文件夹数量: {scene_count}")

def main():
    parser = argparse.ArgumentParser(description='统计scene文件夹数量')
    parser.add_argument('--data_root', type=str,  
                       default='/limx_jeff/tos/limx_mani_data/raw_data/OakInk-v2/data',
                       help='数据路径')
    
    args = parser.parse_args()
    count_scenes(args.data_root)

if __name__ == "__main__":
    main()

"""
使用方法:
python check_scene_num.py
python check_scene_num.py --data_root /path/to/data
"""