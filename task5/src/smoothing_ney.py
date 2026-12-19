"""Kneser-Ney 平滑的概率公式 —— 对应 advance汇报.md 第 5 节 Kneser-Ney 部分。

    P_KN(w)          = N1+(·w) / N1+(··)                                （上下文为空）
    P_KN(w | h)      = P_KN(w | suffix(h))                              （c(h)=0，回退）
    P_KN(w | h)      = max(c(hw)-D, 0)/c(h) + λ(h)·P_KN(w|suffix(h))    （c(h)>0）
    λ(h)             = D · N1+(h·) / c(h)

其中 N1+(h·) 是上下文 h 后出现过多少种不同词（即 len(counter)），
N1+(·w) 是词 w 在多少种不同上下文后出现过（延续计数，不是词频）。
折扣常数 D 取 0.75 / 0.8 这类 0<D<1 的值，可由命令行传入。

本模块递归实现：N=2 时后缀直接退化为 unigram 延续分布；N=3 时先降到
bigram 再降到 unigram，与汇报里的“二元形式特例”口径一致。

------------------------------------------------------------------
统一接口：distribution(models, context, vocab, D=0.75) -> dict[token, prob]
    models  : {n: model}（需含 1..N 阶，至少要 2 阶）；
    context : 长度 n-1 的元组；vocab: 词表集合（含 <END>）；
    返回    : 词表上的概率分布。
------------------------------------------------------------------
"""
from collections import Counter


def _continuation_counts(model):
    """由该阶模型统计 N1+(·w) 与 N1+(··)（延续计数，不是原始词频）。"""
    cont = Counter()
    for _context, counter in model.items():
        for w in counter:
            cont[w] += 1
    return cont, sum(cont.values())


def distribution(models, context, vocab, D=0.75):
    """返回 Kneser-Ney 平滑后 P(w | context) 在词表上的分布。"""
    n = len(context) + 1
    V = len(vocab)
    if V == 0:
        return {}

    # unigram 的 KN 概率取 bigram 模型的延续计数（汇报“二元形式特例”）
    if 2 in models:
        cont_w, cont_total = _continuation_counts(models[2])
    else:                                   # 极端兜底：只有 1 阶时退化为 unigram 计数分布
        cont_w, cont_total = Counter(), 0

    def p_kn(k, ctx, w):
        if k == 1:
            if cont_total == 0:
                return 1.0 / V
            return cont_w.get(w, 0) / cont_total

        counter = models[k].get(ctx)
        total = sum(counter.values()) if counter else 0
        lower = p_kn(k - 1, ctx[1:], w)     # 回退到后缀上下文（去最左 token）

        if total == 0:                      # 情况 B：高阶上下文没见过，直接回退
            return lower

        lam = D * len(counter) / total      # λ(h) = D · N1+(h·) / c(h)
        first = max(counter.get(w, 0) - D, 0) / total
        return first + lam * lower

    return {w: p_kn(n, context, w) for w in vocab}
