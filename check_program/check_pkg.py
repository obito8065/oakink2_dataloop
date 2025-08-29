from pathlib import Path

"""
    本脚本用来检查所有场景中都包含三个要素目录的都有哪些场景

"""

root = Path("/limx_jeff/tos/limx_mani_data/raw_data/OakInk-v2/results")
masks_dir = root / "masks"
joint_dir = root / "joint"
joint_3d_dir = root / "joint_3d"
depth_dir = root / "depth"

def get_scene_names(folder):
    return set([f.name for f in folder.iterdir() if f.is_dir()])

masks_scenes = get_scene_names(masks_dir)
joint_scenes = get_scene_names(joint_dir)
joint_3d_scenes = get_scene_names(joint_3d_dir)
depth_scenes = get_scene_names(depth_dir)

print(f"masks目录下场景数: {len(masks_scenes)}")
print(f"joint目录下场景数: {len(joint_scenes)}")
print(f"joint_3d目录下场景数: {len(joint_3d_scenes)}")
print(f"depth目录下场景数: {len(depth_scenes)}")

common_scenes = masks_scenes & joint_scenes & joint_3d_scenes & depth_scenes

print(f"\n三个目录都包含的场景文件（共{len(common_scenes)}个）:")
for scene in sorted(common_scenes):
    print(scene)\
    
"""
三个目录都包含的场景文件（共279个）:
scene_01__A001++seq__235ac519d522ceb4c947__2023-04-27-20-30-50
scene_01__A001++seq__49793d417b05076e1269__2023-04-27-19-28-42
scene_01__A001++seq__5ad66440a8b11dd306f3__2023-04-27-19-41-45
scene_01__A001++seq__62681ca151e80e850ded__2023-04-27-19-15-13
scene_01__A001++seq__6bf65e89563a90b0221c__2023-04-27-19-00-03
scene_01__A001++seq__775836c590d688b5c072__2023-04-27-20-52-16
scene_01__A001++seq__8420fa617d0a08081df3__2023-04-27-20-42-15
scene_01__A001++seq__9773da991b29c749de35__2023-04-27-18-46-10
scene_01__A001++seq__99369773ed8032d1e35d__2023-04-27-20-48-38
scene_01__A001++seq__ac79435402cf22f24550__2023-04-27-19-32-20
scene_01__A001++seq__c3e9947ed401e54181b6__2023-04-27-20-27-08

"""