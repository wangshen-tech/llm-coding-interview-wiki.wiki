[返回目录](https://github.com/wangshen-tech/llm-coding-interview-wiki/wiki)

$B$ 为批大小，$T$ 为查询长度，$S$ 为上下文长度，$D$ 为模型宽度，$d_h$ 为头宽。代码块可以从上到下依次运行。

## 3.1 LayerNorm 与 RMSNorm

对形为 `[B,T,D]` 的输入，各 token 独立沿最后一维归约。LayerNorm 输出 $\gamma(x-\mu)/\sqrt{\sigma^2+\epsilon}+\beta$，RMSNorm 输出 $\gamma x/\sqrt{\operatorname{mean}(x^2)+\epsilon}$。典型的 RMSNorm 使用一组可学习缩放参数。

~~~~python
import numpy as np


def layer_norm(x, weight=1.0, bias=0.0, eps=1e-5):
    x = np.asarray(x, dtype=float)
    centered = x - x.mean(axis=-1, keepdims=True)
    variance = np.mean(centered**2, axis=-1, keepdims=True)
    return weight * centered / np.sqrt(variance + eps) + bias


def rms_norm(x, weight=1.0, eps=1e-6):
    x = np.asarray(x, dtype=float)
    return x * weight / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + eps)


np.testing.assert_allclose(layer_norm([[2, 2, 2]]), [[0, 0, 0]])
np.testing.assert_allclose(rms_norm([[2, 2, 2]]), [[1, 1, 1]], atol=1e-6)
~~~~

## 3.2 位置编码

**正余弦位置编码。** 对位置 $p$ 和第 $i$ 对通道取角度 $p/10000^{2i/D}$，将正弦与余弦填到相邻通道，再将 `[T,D]` 的位置编码加到词嵌入。

~~~~python
def sinusoidal_positions(length, width, base=10_000):
    positions = np.arange(length)[:, None]
    frequencies = base ** (-np.arange(0, width, 2) / width)
    angles = positions * frequencies
    result = np.empty((length, width))
    result[:, 0::2] = np.sin(angles)
    result[:, 1::2] = np.cos(angles[:, :width // 2])
    return result


np.testing.assert_allclose(sinusoidal_positions(1, 5), [[0, 1, 0, 1, 0]])
~~~~

**旋转位置编码 RoPE。** 对 Q 和 K 的通道分对，每对乘二维旋转矩阵 $R(p\omega_i)$。矩阵相乘满足 $R(p\omega_i)^\top R(q\omega_i)=R((q-p)\omega_i)$，所以分数能表达相对位移。解码时使用真实位置 ID，缓存内的 K 可以预先旋转。

~~~~python
def rope(x, positions, base=10_000):
    # x [...,T,d_h]，positions [T]。
    x = np.asarray(x, dtype=float)
    width = x.shape[-1]
    if width % 2:
        raise ValueError("旋转维度必须是偶数")
    angles = np.asarray(positions)[:, None] * base ** (
        -np.arange(0, width, 2) / width
    )
    cos, sin = np.cos(angles), np.sin(angles)
    even, odd = x[..., 0::2], x[..., 1::2]
    output = np.empty_like(x)
    output[..., 0::2] = even * cos - odd * sin
    output[..., 1::2] = even * sin + odd * cos
    return output


vector = np.array([[1.0, 2.0, 3.0, 4.0]])
np.testing.assert_allclose(rope(vector, [0]), vector)
np.testing.assert_allclose(np.linalg.norm(rope(vector, [11])), np.linalg.norm(vector))
~~~~

此代码用相邻通道配对。前后半区配对的实现需要让权重布局和旋转函数采用同一约定。

## 3.3 多头注意力 MHA

公式为 $\operatorname{softmax}(QK^\top/\sqrt{d_h}+M)V$。以 Q 为例，线性投影从 `[B,T,D]` 变成 `[B,T,H*d_h]`，重排为 `[B,H,T,d_h]`。分数以 Key 轴做 softmax，聚合结果将头拼回 `[B,T,H*d_h]` 再乘输出矩阵。

掩码记作 `allowed`，`True` 表示可见。可传 `[T,S]`，逐样本掩码则采用 `[B,1,1,T,S]` 以广播到分组分数张量。

~~~~python
def masked_softmax(scores, allowed=None):
    if allowed is not None:
        scores = np.where(allowed, scores, -np.inf)
    maximum = scores.max(axis=-1, keepdims=True)
    maximum = np.where(np.isfinite(maximum), maximum, 0.0)
    numerator = np.exp(scores - maximum)
    total = numerator.sum(axis=-1, keepdims=True)
    return np.divide(numerator, total, out=np.zeros_like(numerator), where=total > 0)


def attend_heads(q, k, v, allowed=None):
    batch, query_heads, length, width = q.shape
    kv_heads = k.shape[1]
    if query_heads % kv_heads:
        raise ValueError("查询头数必须是 KV 头数的整数倍")
    grouped_q = q.reshape(batch, kv_heads, query_heads // kv_heads, length, width)
    scores = np.einsum("bgqtd,bgsd->bgqts", grouped_q, k) / np.sqrt(width)
    probabilities = masked_softmax(scores, allowed)
    output = np.einsum("bgqts,bgsd->bgqtd", probabilities, v)
    return output.reshape(batch, query_heads, length, v.shape[-1])


def attention_layer(query, context, weights, query_heads, kv_heads, allowed=None):
    wq, wk, wv, wo = weights  # 各矩阵按 [输入维,输出维] 排列。
    batch, t, _ = query.shape
    s = context.shape[1]
    q = (query @ wq).reshape(batch, t, query_heads, -1).transpose(0, 2, 1, 3)
    k = (context @ wk).reshape(batch, s, kv_heads, -1).transpose(0, 2, 1, 3)
    v = (context @ wv).reshape(batch, s, kv_heads, -1).transpose(0, 2, 1, 3)
    states = attend_heads(q, k, v, allowed)
    return states.transpose(0, 2, 1, 3).reshape(batch, t, -1) @ wo


def causal_mask(query_positions, key_positions):
    return np.asarray(key_positions)[None, :] <= np.asarray(query_positions)[:, None]


rng = np.random.default_rng(3)
x = rng.normal(size=(1, 3, 8))
allowed = causal_mask(np.arange(3), np.arange(3))
assert attention_layer(x, x, [np.eye(8)] * 4, 2, 2, allowed).shape == x.shape
~~~~

MHA 令 `query_heads == kv_heads`。自注意力的 Q、K、V 来自同一输入序列。交叉注意力的 Q 来自解码器，K、V 来自编码器的输出。

## 3.4 多查询注意力 MQA

保留 $H_q$ 个查询头，让所有头共享一组 K、V。8 个 Q 头且头宽为 64 时，Q 的投影宽为 512，K 和 V 各为 64。设置 `kv_heads=1` 即可复用上节实现。

~~~~python
q = rng.normal(size=(1, 8, 3, 4))
k = rng.normal(size=(1, 1, 3, 4))
v = rng.normal(size=k.shape)
np.testing.assert_allclose(
    attend_heads(q, k, v, allowed),
    attend_heads(q, np.repeat(k, 8, axis=1), np.repeat(v, 8, axis=1), allowed),
)
~~~~

## 3.5 分组查询注意力 GQA

每组 $g=H_q/H_{kv}$ 个查询头，共享一个 KV 头。顺序分组时，第 $h$ 个查询头用第 $\lfloor h/g\rfloor$ 个 KV 头。8 个查询头和 2 个 KV 头时，0–3 使用 KV 0，4–7 使用 KV 1。缓存容量随 KV 头数线性变化。

~~~~python
k = rng.normal(size=(1, 2, 3, 4))
v = rng.normal(size=k.shape)
np.testing.assert_allclose(
    attend_heads(q, k, v, allowed),
    attend_heads(q, np.repeat(k, 4, axis=1), np.repeat(v, 4, axis=1), allowed),
)
~~~~

## 3.6 Transformer 编码器与解码器

编码器允许输入 token 互相注意，按需屏蔽填充。编码器—解码器架构中的解码器先计算因果自注意力，再用交叉注意力读取编码器输出。仅解码器模型用因果自注意力完成自回归预测。

下面展示 Pre-Norm。传入的 `self_attention` 和 `cross_attention` 可用上节带权重的投影实现绑定成函数，`feed_forward` 接收一个张量。

~~~~python
def encoder_block(x, self_attention, feed_forward, mask=None):
    normalized = layer_norm(x)
    x = x + self_attention(normalized, normalized, mask)
    return x + feed_forward(layer_norm(x))


def decoder_block(x, self_attention, feed_forward, *,
                  memory=None, cross_attention=None, source_mask=None):
    positions = np.arange(x.shape[1])
    normalized = layer_norm(x)
    x = x + self_attention(normalized, normalized, causal_mask(positions, positions))
    if memory is not None:
        x = x + cross_attention(layer_norm(x), memory, source_mask)
    return x + feed_forward(layer_norm(x))
~~~~

## 3.7 FFN 前馈层

每个位置单独做 $\sigma(XW_1+b_1)W_2+b_2$。第一层把 $D$ 扩到 $D_{\mathrm{ff}}$，第二层投影回 $D$，输出可以与输入做残差相加。

~~~~python
def feed_forward(x, up, up_bias, down, down_bias):
    hidden = np.maximum(x @ up + up_bias, 0)
    return hidden @ down + down_bias


up = rng.normal(size=(8, 16))
down = rng.normal(size=(16, 8))
assert feed_forward(x, up, 0, down, 0).shape == x.shape
~~~~
