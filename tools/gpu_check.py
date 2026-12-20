import torch

# 检查是否有可用的CUDA设备
print("CUDA是否可用:", torch.cuda.is_available())

if torch.cuda.is_available():
    # 查看可用的GPU数量
    print("GPU数量:", torch.cuda.device_count())
    
    # 查看当前使用的GPU索引
    print("当前GPU索引:", torch.cuda.current_device())
    
    # 查看GPU名称
    print("GPU名称:", torch.cuda.get_device_name(torch.cuda.current_device()))
else:
    print("没有可用的GPU，PyTorch将使用CPU")