# 大模型面试手写笔记

从机器学习基础到大模型推理、对齐、RAG 和 Agent。各页包含原理、公式和可照着实现的 Python 示例。

## 目录

| 章节 | 内容 |
| --- | --- |
| [01 机器学习](https://github.com/wangshen-tech/llm-coding-interview-wiki/wiki/01%E2%80%90%E6%9C%BA%E5%99%A8%E5%AD%A6%E4%B9%A0) | 线性回归、逻辑回归、K-Means、K 近邻 |
| [02 深度学习](https://github.com/wangshen-tech/llm-coding-interview-wiki/wiki/02%E2%80%90%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0) | 正则化、F1 与 AUC、梯度下降、激活与损失函数、Adam、MLP |
| [03 Transformer](https://github.com/wangshen-tech/llm-coding-interview-wiki/wiki/03%E2%80%90Transformer) | 归一化、位置编码、MHA、MQA、GQA、编码器与解码器、FFN |
| [04 推理优化与微调](https://github.com/wangshen-tech/llm-coding-interview-wiki/wiki/04%E2%80%90%E6%8E%A8%E7%90%86%E4%BC%98%E5%8C%96%E4%B8%8E%E5%BE%AE%E8%B0%83) | KV Cache、LoRA 与 QLoRA、FlashAttention、MLA、SwiGLU |
| [05 解码策略](https://github.com/wangshen-tech/llm-coding-interview-wiki/wiki/05%E2%80%90%E8%A7%A3%E7%A0%81%E7%AD%96%E7%95%A5) | 贪心解码、束搜索、温度、Top-K、Top-P |
| [06 强化学习与对齐](https://github.com/wangshen-tech/llm-coding-interview-wiki/wiki/06%E2%80%90%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0%E4%B8%8E%E5%AF%B9%E9%BD%90) | 策略梯度与优势、PPO、DPO、GRPO |
| [07 RAG](https://github.com/wangshen-tech/llm-coding-interview-wiki/wiki/07%E2%80%90RAG) | 文本切分、BM25、向量检索、RRF、MMR、问答流水线 |
| [08 Agent](https://github.com/wangshen-tech/llm-coding-interview-wiki/wiki/08%E2%80%90Agent) | 工具描述与注册、ReAct、工具调用循环、摘要记忆、计划与执行 |
| [09 其他手写题](https://github.com/wangshen-tech/llm-coding-interview-wiki/wiki/09%E2%80%90%E5%85%B6%E4%BB%96%E6%89%8B%E5%86%99%E9%A2%98) | 卷积、BPE、BatchNorm、滑动窗口、PagedAttention、分布式训练 |

## 常考题

| 方向 | 练习问题 |
| --- | --- |
| 基础算法 | 手写线性回归的目标函数和参数更新。实现 K-Means 的分配与质心更新。 |
| 损失函数 | 从 logits 稳定计算交叉熵。推导 $H(p,q)=H(p)+D_{\mathrm{KL}}(p\Vert q)$。 |
| 归一化 | 实现 LayerNorm 与 RMSNorm，指出各自归约的轴和可学习参数。 |
| 注意力 | 跟踪 MHA 中的张量形状。给定 8 个查询头与 2 个 KV 头，写出 GQA 的头映射。 |
| 微调 | 实现 LoRA 前向与权重合并，解释低秩支路的初始化。 |
| 对齐 | 写 PPO 裁剪目标、DPO 偏好损失、GRPO 组内优势，明确使用的是当前、旧策略还是参考模型的概率。 |

选题参考 ra哥的《大模型面试：手撕题手册》。讲解和代码独立编写。
