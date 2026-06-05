import torch  # 导入 PyTorch 主库，提供张量、模型推理等基础能力
from transformers import AutoTokenizer, AutoModel  # 从 Transformers 库导入分词器和模型的“自动选择”类

# 1. 加载一个预训练模型的 Tokenizer（分词器）和 Embedding 层
# 这里用一个轻量级的 BERT 模型
model_name = "bert-base-chinese"  # 定义模型名称（字符串），用于从 Hugging Face 下载/加载模型
tokenizer = AutoTokenizer.from_pretrained(model_name)  # 用模型名加载分词器；from_pretrained 会自动下载并缓存
model = AutoModel.from_pretrained(model_name)  # 用模型名加载模型；AutoModel 返回基础模型（不含任务头）

# 2. 原始文本
text = "科研小白冲鸭"  # 准备输入文本（Python 字符串），后续将被分词并转成 ID

# 3. 步骤一：转化为 Token ID
inputs = tokenizer(text, return_tensors="pt")  # 调用分词器；return_tensors="pt" 表示返回 PyTorch 张量
print("--- 步骤一：Token 化结果 ---")  # 打印标题说明，便于区分输出内容
print("Tokens:", tokenizer.convert_ids_to_tokens(inputs["input_ids"][0]))  # 将 token id 转回 token；[0] 取出 batch 第 1 条
print("Token IDs:", inputs["input_ids"])  # 打印 token id 张量（形状一般为 [batch, seq_len]）
# 注意：BERT 会自动加上 [CLS] 表示开头，[SEP] 表示结尾

# 4. 步骤二：通过 Embedding 变成高维向量
with torch.no_grad():  # 关闭梯度计算，减少内存与计算开销（推理场景常用）
    outputs = model(**inputs)  # **inputs 将字典展开为关键字参数（等价于 model(input_ids=..., attention_mask=...)）

# 提取最后的隐藏层状态（包含了 Embedding 及上下文特征）
embeddings = outputs.last_hidden_state  # 张量形状通常为 [batch, seq_len, hidden_dim]

print("\n--- 步骤二：Embedding 结果 ---")  # 打印标题说明，前面 \n 让输出换行更清晰
print("Embedding 的矩阵形状 (Batch_size, Sequence_length, Hidden_dim):")  # 输出形状含义说明
print(embeddings.shape)  # 打印张量形状，便于确认维度是否符合预期
# 输出类似 torch.Size([1, 8, 768]) -> 1 句话，8 个 Token，每个 Token 由 768 个数字组成