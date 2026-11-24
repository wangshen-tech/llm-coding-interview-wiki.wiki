[返回目录](https://github.com/wangshen-tech/llm-coding-interview-wiki/wiki)

RAG 先从资料找相关片段，再让模型根据这些片段回答。本页使用统一的片段 ID 连接稀疏检索、向量检索、重排和答案引用。

## 7.1 递归文本切分

固定长度切分可能割裂段落和句子。递归切分按段落、换行、句号、空格的优先级找边界，最后退到字符切分。下例每段最多 `size` 个字符，下一段从上段末尾往回 `overlap` 个字符，最短步长大于零。实际系统可以按 tokenizer 的 token 数做同样预算。

~~~~python
from collections import Counter, defaultdict
import re
import numpy as np


def split_recursive(text, size=180, overlap=30, separators=("\n\n", "\n", "。", " ")):
    if not 0 <= overlap < size:
        raise ValueError("重叠必须小于片段长度")
    min_length = max(overlap + 1, size // 2)

    def boundary(start, limit, level=0):
        if level == len(separators):
            return limit
        separator = separators[level]
        start_search = max(start, start + min_length - len(separator))
        index = text.rfind(separator, start_search, limit)
        if index >= 0:
            return index + len(separator)
        return boundary(start, limit, level + 1)

    chunks = []
    start = 0
    while start < len(text):
        limit = min(start + size, len(text))
        end = limit if limit == len(text) else boundary(start, limit)
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


sample = "一二三四五六七八九十"
assert split_recursive(sample, size=5, overlap=2) == ["一二三四五", "四五六七八", "七八九十"]
~~~~

## 7.2 BM25 稀疏检索

BM25 按查询词在文档中的出现频率打分。IDF 提高稀有词的贡献，词频饱和限制同词反复出现的收益，长度项抵消长文档天然出现更多词的倾向。文档数为 $N$，包含词 $t$ 的文档数为 $n_t$，词频为 $f$。

$$
\operatorname{IDF}(t)=\log\left(1+\frac{N-n_t+0.5}{n_t+0.5}\right),\quad
\operatorname{term}(t,d)=\operatorname{IDF}(t)\frac{f(k_1+1)}{f+k_1(1-b+b|d|/\overline{|d|})}.
$$

~~~~python
def tokenize(text):
    # 示例英文按词、中文按字。索引和查询采用同一规则。
    return re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.lower())


class BM25:
    def __init__(self, documents, k1=1.2, b=0.75):
        self.counts = [Counter(tokenize(document)) for document in documents]
        self.lengths = np.array([sum(counts.values()) for counts in self.counts])
        self.mean_length = float(self.lengths.mean()) if len(self.lengths) else 0.0
        self.df = Counter()
        for counts in self.counts:
            self.df.update(counts.keys())
        self.k1, self.b = k1, b

    def score(self, query):
        size = len(self.counts)
        scores = np.zeros(size)
        if not self.mean_length:
            return scores
        penalty = self.k1 * (1 - self.b + self.b * self.lengths / self.mean_length)
        for term in dict.fromkeys(tokenize(query)):
            if term not in self.df:
                continue
            df = self.df[term]
            idf = np.log1p((size - df + 0.5) / (df + 0.5))
            frequency = np.array([counts[term] for counts in self.counts])
            scores += idf * frequency * (self.k1 + 1) / (frequency + penalty)
        return scores


assert BM25(["GPU kernel 优化", "SQL 索引"]).score("GPU").argmax() == 0
~~~~

## 7.3 向量检索

把每个片段映射成等长向量并归一化。给定查询向量 $q$，余弦相似度为 $q^\top d/(\lVert q\rVert\lVert d\rVert)$。向量预归一化后用矩阵乘法一次求出所有分数。下例做精确搜索，百万量级的系统可改用 ANN 索引。

~~~~python
def unit_vectors(vectors):
    vectors = np.asarray(vectors, dtype=float)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)


class VectorStore:
    def __init__(self, embeddings):
        self.vectors = unit_vectors(embeddings)  # [N,D]

    def search(self, query_vector, k):
        scores = self.vectors @ unit_vectors(query_vector)
        indexes = np.argsort(-scores, kind="stable")[:k]
        return [(int(i), float(scores[i])) for i in indexes]


store = VectorStore([[3, 0], [0, 2]])
assert store.search([1, 0], 1) == [(0, 1.0)]
~~~~

## 7.4 RRF 混合检索融合

BM25 分数和余弦分数各有尺度。RRF 为片段 $d$ 汇总各列表中的排名倒数，$s(d)=\sum_{j:d\in L_j}1/(c+\operatorname{rank}_{L_j}(d))$。排名从 1 开始。出现在多路前列的片段会积累更多分数。

~~~~python
def rrf(rankings, constant=60):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(dict.fromkeys(ranking), start=1):
            scores[item] += 1.0 / (constant + rank)
    return sorted(scores, key=scores.get, reverse=True)


assert rrf([[10, 12, 4], [12, 6, 10]])[0] == 12
~~~~

## 7.5 MMR 最大边际相关性

从候选中迭代取片段。每次选择使 $\lambda\operatorname{sim}(q,d)-(1-\lambda)\max_{s\in S}\operatorname{sim}(d,s)$ 最大的一项，$S$ 是已经选中的集合。第一项只按查询相关度选。较小的 $\lambda$ 更重视片段之间的差异。

~~~~python
def mmr(query_vector, candidates, k, weight=0.7):
    vectors = unit_vectors(candidates)
    relevance = vectors @ unit_vectors(query_vector)
    pending = list(range(len(vectors)))
    selected = []
    for _ in range(min(k, len(vectors))):
        scores = weight * relevance[pending]
        if selected:
            similarity = vectors[pending] @ vectors[selected].T
            scores -= (1 - weight) * similarity.max(axis=1)
        selected.append(pending.pop(int(scores.argmax())))
    return selected


assert mmr([1, 0], [[1, 0], [1, 0], [0.8, 0.6]], 2, weight=0.4) == [0, 2]
~~~~

## 7.6 完整 RAG 流水线

入库时保留文档名和片段编号，建立词项与向量索引。查询时先做两路召回，再做排名融合与多样性选择。最后给生成函数传入编号材料，输出答案和对应来源。可分别用 Recall@k 检查检索、用证据核对答案的事实主张。

~~~~python
def make_rag(documents, embed, generate):
    chunks = [(f"{name}#{i}", chunk)
              for name, text in documents.items()
              for i, chunk in enumerate(split_recursive(text), start=1)]
    if not chunks:
        raise ValueError("需要可检索的内容")
    sparse = BM25([text for _, text in chunks])
    embeddings = np.asarray([embed(text) for _, text in chunks], dtype=float)
    store = VectorStore(embeddings)

    def answer(question, *, retrieve=8, use=3):
        query_vector = embed(question)
        scores = sparse.score(question)
        lexical = [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0]
        dense = [i for i, _ in store.search(query_vector, retrieve)]
        shortlist = rrf([lexical[:retrieve], dense])[:retrieve]
        if not shortlist:
            return "未检索到相关材料。", []
        chosen = mmr(query_vector, embeddings[shortlist], use)
        sources = [chunks[shortlist[i]] for i in chosen]
        context = "\n\n".join(
            f"[{i}] {source}\n{text}" for i, (source, text) in enumerate(sources, start=1)
        )
        prompt = f"根据材料回答问题并附引用编号。材料不足时说明。\n问题\n{question}\n材料\n{context}"
        return generate(prompt), sources

    return answer


def toy_embed(text):
    return [text.count(term) for term in ("向量", "检索", "卷积")]


def extract_first_passage(prompt):
    return prompt.split("\n材料\n", 1)[1].split("\n\n", 1)[0]


answer = make_rag({"检索笔记": "向量检索可以用余弦相似度。", "视觉笔记": "卷积核滑过图像。"},
                  toy_embed, extract_first_passage)
text, evidence = answer("向量检索用什么相似度？", use=1)
assert evidence[0][0] == "检索笔记#1"
assert "余弦相似度" in text
~~~~
