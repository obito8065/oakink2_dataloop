
import sys
sys.path.append('/limx_jeff/tos/users/Jarvee/OakInk2/src')
from oakink2_toolkit.dataset import OakInk2__Dataset

import pickle

left_hand_path = "/limx_jeff/tos/users/Jarvee/OakInk2/asset/mano_v1_2/models/MANO_LEFT.pkl"
with open(left_hand_path, 'rb') as file:
    left_hand = pickle.load(file, encoding='latin1')

left_hand.keys()
#dict_keys(['hands_components', 'f', 'J_regressor', 'kintree_table', 'J', 'bs_style', 'hands_coeffs', 'weights', 'posedirs', 'hands_mean', 'v_template', 'shapedirs', 'bs_type'])
left_hand["hands_components"]
left_hand["hands_coeffs"]
left_hand["J"] # 16,3




# Load the dataset
oi2_data = OakInk2__Dataset(
    dataset_prefix='/limx_jeff/tos/limx_mani_data/raw_data/OakInk-v2/',
    return_instantiated=True,   # set to False if only metainfo wanted
    anno_offset='anno_preview',
    # obj_offset='object_repair', # set to 'object_raw' for downsampled object raw scans
    obj_offset='object_raw', # set to 'object_raw' for downsampled object raw scans
    affordance_offset="object_affordance",
)
seq_key ="scene_01__A001/seq__07bb164dc3d3873d6389__2023-04-27-20-45-29"
# seq_key ="scene_01__A001/seq__4c966751912ef4687b87__2023-04-27-18-41-04"

# Load sequence
complex_task_data = oi2_data.load_complex_task(seq_key)

breakpoint()

for key in complex_task_data.keys():
    print(key)
complex_task_data["smplx_param"].keys() 
#dict_keys(['body_shape', 'expr_shape', 'jaw_pose', 'leye_pose', 'reye_pose', 'world_rot', 'world_tsl', 'body_pose', 'left_hand_pose', 'right_hand_pose'])

# complex_task_data["smplx_param"]['body_shape']
complex_task_data["smplx_param"]['body_pose']           #torch.Size([6407, 21, 4])
complex_task_data["smplx_param"]['left_hand_pose'] # torch.Size([10449, 15, 4])
complex_task_data["lh_param"].keys()
complex_task_data["lh_param"]['pose_coeffs']  # torch.Size([6407, 16, 4])
complex_task_data["lh_param"]['tsl']    # torch.Size([6407, 3])
complex_task_data["lh_param"]['betas'] # （手部形状参数）torch.Size([6407, 10])

# complex_task_data["scene_desc"] 






# primitive_task_data_list = oi2_data.load_primitive_task(complex_task_data)
# for key in primitive_task_data_list[0].keys():
#     print(key)
# breakpoint()

# Load a certain object & affordance
# obj_id = primitive_task_data_list[1].task_obj_list[0]
affordance_data = oi2_data.load_affordance(obj_id, return_instantiated=True) # or set return_instantiated for metainfo only 

"""
(Pdb) complex_task_data["smplx_param"]['body_pose'][0] 
tensor([[ 1.0000,  0.0000,  0.0000,  0.0000],
        [ 1.0000,  0.0000,  0.0000,  0.0000],
        [ 0.9977, -0.0278,  0.0048, -0.0609],
        [ 1.0000,  0.0000,  0.0000,  0.0000],
        [ 1.0000,  0.0000,  0.0000,  0.0000],
        [ 0.9990,  0.0329, -0.0231,  0.0175],
        [ 1.0000,  0.0000,  0.0000,  0.0000],
        [ 1.0000,  0.0000,  0.0000,  0.0000],
        [ 0.9986, -0.0527,  0.0100,  0.0024],
        [ 1.0000,  0.0000,  0.0000,  0.0000],
        [ 1.0000,  0.0000,  0.0000,  0.0000],
        [ 0.9939,  0.0981, -0.0218, -0.0452],
        [ 0.9889, -0.1194, -0.0887,  0.0072],
        [ 0.9814, -0.1469,  0.1231, -0.0089],
        [ 0.9913,  0.0872,  0.0441,  0.0885],
        [ 0.9845,  0.1358, -0.0976,  0.0523],
        [ 0.9740,  0.1662,  0.1514, -0.0294],
        [ 0.9983,  0.0393,  0.0177, -0.0398],
        [ 0.9957, -0.0829,  0.0051,  0.0400],
        [ 0.9911, -0.0426,  0.1219,  0.0338],
        [ 0.9835, -0.0045, -0.1181, -0.1371]])

"""