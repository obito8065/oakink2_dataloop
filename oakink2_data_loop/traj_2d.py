import json


class Traj2DEncoder(json.JSONEncoder):
    def iterencode(self, o, _one_shot=False):
        def replace_traj(obj):
            if isinstance(obj, dict):
                new_obj = {}
                for k, v in obj.items():
                    if k == "traj" and isinstance(v, list):
                        # 将traj转为一行字符串
                        new_obj[k] = "__TRAJ_PLACEHOLDER__"
                        new_obj["__traj_data__"] = v
                    else:
                        new_obj[k] = replace_traj(v)
                return new_obj
            elif isinstance(obj, list):
                return [replace_traj(i) for i in obj]
            else:
                return obj

        def restore_traj(s, obj):
            # 用正则将__TRAJ_PLACEHOLDER__替换为横向的traj
            import re
            def _replace(match):
                idx = int(match.group(1))
                traj_data = obj[idx]["__traj_data__"]
                return '"traj": ' + json.dumps(traj_data, ensure_ascii=False)
            # 找到所有trajs2d
            pattern = r'"traj": "__TRAJ_PLACEHOLDER__"'
            matches = list(re.finditer(pattern, s))
            if not matches:
                return s
            # 找到所有trajs2d对象
            traj_objs = []
            def find_trajs2d(obj):
                if isinstance(obj, dict):
                    if "traj" in obj and "__traj_data__" in obj:
                        traj_objs.append(obj)
                    for v in obj.values():
                        find_trajs2d(v)
                elif isinstance(obj, list):
                    for i in obj:
                        find_trajs2d(i)
            find_trajs2d(obj)
            # 替换
            for idx, m in enumerate(matches):
                s = s[:m.start()] + '"traj": ' + json.dumps(traj_objs[idx]["__traj_data__"], ensure_ascii=False) + s[m.end():]
            # 删除 __traj_data__
            s = re.sub(r',\s*"__traj_data__": \[.*?\]', '', s, flags=re.DOTALL)
            return s

        # 先递归替换traj
        replaced = replace_traj(o)
        # 用原始的indent编码
        s = super().iterencode(replaced, _one_shot)
        s = ''.join(s)
        # 恢复traj为横向
        s = restore_traj(s, replaced)
        yield s