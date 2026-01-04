import numpy as np

# 替换为你的任意一个NPZ文件路径（比如cat.npz）
NPZ_PATH = "D:\\sketch_project\\data_gen\\cat.npz"

# 加载NPZ并打印所有字段名
data = np.load(NPZ_PATH, allow_pickle=True)
print("NPZ文件包含的所有字段：", data.files)
# 打印第一个数据的形状（确认格式）
if len(data.files) > 0:
    print(f"字段{data.files[0]}的第一条数据形状：", data[data.files[0]][0].shape)