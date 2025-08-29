import pickle

pkl_path = "/limx_jeff/tos/limx_mani_data/raw_data/OakInk-v2/anno_preview/scene_01__A001++seq__4c966751912ef4687b87__2023-04-27-18-41-04.pkl"

with open(pkl_path, 'rb') as f:
    data = pickle.load(f)

# 打印cam_intr和cam_extr的内容
print("cam_intr keys for each camera:")
for cam, intr_dict in data['cam_intr'].items():
    print(f"  {cam}: keys={list(intr_dict.keys())[:10]} (type: {type(list(intr_dict.keys())[0])})")

intr_dict = data['cam_intr']['egocentric']
print(f"egocentric cam_intr keys: {list(intr_dict.keys())[:10]}")
print(f"key type: {type(list(intr_dict.keys())[0])}")

# print("\ncam_extr (first index for each camera):")
# for cam, extr_dict in data['cam_extr'].items():
#     first_idx = sorted(extr_dict.keys())[0]
#     print(f"  {cam} [{first_idx}]:\n{extr_dict[first_idx]}")

# print("\ncam_extr (number of extrinsics for each camera):")
# for cam, extr_dict in data['cam_extr'].items():
#     print(f"  {cam}: {len(extr_dict)} extrinsics")

# print("\ncam (first index for each camera):")
# for cam, extr_dict in data['cam_extr'].items():
#     first_idx = sorted(extr_dict.keys())[0]
#     print(f"  {cam} [{first_idx}]:\n{extr_dict[first_idx]}")


# print("Keys in the pkl file:")
# for k, v in data.items():
#     print(f"{k}: type={type(v)}", end='')
#     if hasattr(v, 'shape'):
#         print(f", shape={v.shape}")
#     elif isinstance(v, dict):
#         print(f", dict_keys={list(v.keys())}")
#     elif isinstance(v, list):
#         print(f", list_len={len(v)}")
#     else:
#         print()

"""
cam_intr (first index for each camera):
  allocentric_top [2]:
[[606.40924072   0.         428.36630249]
 [  0.         605.27886963 247.17018127]
 [  0.           0.           1.        ]]
  allocentric_left [2]:
[[605.44244385   0.         430.88378906]
 [  0.         603.79516602 242.01353455]
 [  0.           0.           1.        ]]
  allocentric_right [2]:
[[605.26257324   0.         434.24356079]
 [  0.         603.65667725 245.36172485]
 [  0.           0.           1.        ]]
  egocentric [2]:
[[605.91473389   0.         431.9826355 ]
 [  0.         604.887146   251.81233215]
 [  0.           0.           1.        ]]

cam_extr (first index for each camera):
  allocentric_top [2]:
[[-0.99909714  0.04092251 -0.01141267 -0.00590279]
 [-0.01971619 -0.68457507 -0.72867568  0.09482349]
 [-0.03763206 -0.72779277  0.68476383  1.10266861]
 [ 0.          0.          0.          1.        ]]
  allocentric_left [2]:
[[-0.50099104  0.03866942  0.86458814 -0.18429009]
 [-0.12534102 -0.99171073 -0.02827456  0.00921659]
 [ 0.85632798 -0.12253366  0.50168506  0.9072451 ]
 [ 0.          0.          0.          1.        ]]
  allocentric_right [2]:
[[-0.62847942 -0.12466454 -0.76777104  0.20480621]
 [ 0.56864717 -0.74711941 -0.34416999 -0.07458595]
 [-0.53071086 -0.65289458  0.54043931  1.02823547]
 [ 0.          0.          0.          1.        ]]
  egocentric [2]:
[[ 0.99473532 -0.0603994  -0.08278672  0.05807769]
 [ 0.0075867  -0.76222807  0.64726415  0.03696863]
 [-0.10219671 -0.64448452 -0.75775701  0.63040112]
 [ 0.          0.          0.          1.        ]]

"""