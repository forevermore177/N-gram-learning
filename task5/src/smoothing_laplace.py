"""Laplace（加一）平滑的概率公式 —— 对应 advance汇报.md 第 4 节。

    P(w | h) = (count(h, w) + alpha) / (count(h) + alpha * |V|)

alpha=1 即课本里的“加一平滑”。当上下文 h 从未出现过时 count(h)=0，
公式自动退化为均匀分布 1/|V|，因此不会出现 P=0（困惑度爆炸）。

------------------------------------------------------------------
统一接口（与 smoothing_interpolation.py / smoothing_ney.py 一致）：
    distribution(models, context, vocab, **params) -> dict[token, prob]

    models  : {n: model}，model[context] = Counter(后继 token -> 次数)，
              由项目根目录 src/model.py 的 build_ngram_model 构建；
    context : 长度 n-1 的元组（可含 <START>；n=1 时是空元组）；
    vocab   : 词表集合，调用方负责包含 <END>；
    返回    : vocab 中每个 token 的归一化概率（供生成器按概率采样）。
------------------------------------------------------------------
"""


def distribution(models, context, vocab, alpha=1.0):
    """返回 Laplace 平滑后 P(w | context) 在词表上的分布。"""
    n = len(context) + 1
    model = models[n]
    counter = model.get(context) or {}   # 上下文从未出现时 → 均匀兜底 1/|V|
    V = len(vocab)
    if V == 0:
        return {}

    total = sum(counter.values())
    denom = total + alpha * V
    if denom <= 0:                      # alpha=0 且上下文没见过：退化为均匀分布
        return {w: 1.0 / V for w in vocab}

    return {w: (counter.get(w, 0) + alpha) / denom for w in vocab}
