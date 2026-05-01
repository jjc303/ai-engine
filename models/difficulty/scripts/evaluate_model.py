import numpy as np

# 加载npy文件
embeddings = np.load('embeddings.npy')

print(f'向量数组形状: {embeddings.shape}')
print(f'向量维度: {embeddings.shape[1]}')
print(f'题目数量: {embeddings.shape[0]}')
print(f'数据类型: {embeddings.dtype}')
print(f'第一个向量示例: {embeddings[0][:5]}...')  # 只显示前5个元素