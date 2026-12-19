"""线性插值（Jelinek-Mercer）平滑的概率公式 —— 对应 advance汇报.md 第 5 节。

汇报中写作：

    P(w) = λ · P_3(w | 二元上下文) + (1-λ) · P_2(w | 一元上下文)

并注明“右侧按古典模型计数概率”计算。本模块把它递归化，以兼容 N=2 和 N=3：

    N=2:  P(w | h1) = λ · P_ML2(w | h1) + (1-λ) · P_ML1(w)
    N=3:  P(w | h2) = λ · P_ML3(w | h2) + (1-λ) · P(w | suffix(h2))

其中 P_MLk 就是 count(h,w)/count(h)（古典计数概率，未见上下文记为 0）。
最低阶 P_ML1 是 unigram 计数概率；词表来自训练语料，故每个词的 P_ML1>0，
整条插值链不会给出 0 概率，无需额外兜底。

------------------------------------------------------------------
统一接口：distribution(models, context, vocab, lam=0.2) -> dict[token, prob]
    models  : {n: model}（需含 1..N 阶）；context: 长度 n-1 的元组；
    vocab   : 词表集合（含 <END>）；返回值按词表归一化。
------------------------------------------------------------------
"""


def _ml_prob(model, context, token):
    """古典计数概率 count(context, token) / count(context)，未见则为 0。"""
    counter = model.get(context)
    if not counter:
        return 0.0
    total = sum(counter.values())
    return counter.get(token, 0) / total


def distribution(models, context, vocab, lam=0.2):
    """返回线性插值平滑后 P(w | context) 在词表上的分布。"""
    n = len(context) + 1

    def p_level(k, ctx):
        if k == 1:                                   # 递归终点：unigram
            return {w: _ml_prob(models[1], (), w) for w in vocab}
        higher = {w: _ml_prob(models[k], ctx, w) for w in vocab}
        lower = p_level(k - 1, ctx[1:])              # 去掉最左边一个 token 的后缀上下文
        return {w: lam * higher[w] + (1 - lam) * lower[w] for w in vocab}

    return p_level(n, context)
