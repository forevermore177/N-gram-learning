"""generate.py —— 通用 N-gram 文本续写生成器（task5）

在已有 src/ 与 advance_src/ 模板基础上扩展：不再按“计数权重”直接采样，
而是把概率估计交给三个可插拔的平滑模块（公式文件）：

    smoothing_laplace.py       Laplace 加一平滑
    smoothing_interpolation.py 线性插值 Jelinek-Mercer
    smoothing_ney.py           Kneser-Ney 平滑

三者都提供同一接口 distribution(models, context, vocab, **params) -> {token: prob}，
本文件只负责“按这个分布掷骰子 + 滑动窗口 + 写文件”，所以换平滑公式不用改生成器。

用法示例（在项目根目录运行，详见 task5/README.md）：

    python3 task5/src/generate.py --smoothing laplace --ns 2 3 --out task5/result/laplace.txt
    python3 task5/src/generate.py --smoothing interpolation --lambda 0.1 0.15 0.2 \
        --out task5/result/interpolation.txt
    python3 task5/src/generate.py --smoothing ney --discount 0.75 0.8 \
        --out task5/result/ney.txt

候选集默认 --candidates observed：只在“该上下文确实见过”的后继里按平滑概率采样，
与原 src/generate.py 的采样口径一致，续写更连贯；--candidates all 则在全词表上采样。
所有参数都能在命令行指定。
"""
import argparse
import hashlib
import random
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]          # .../AI07-NGram

# 复用项目已有实现：分词、建 N-gram 模型
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(SCRIPT_DIR))
from tokenizer import load_corpus, detokenize, START, END   # noqa: E402
from model import build_ngram_model                         # noqa: E402
from smoothing_laplace import distribution as laplace_dist   # noqa: E402
from smoothing_interpolation import distribution as interp_dist  # noqa: E402
from smoothing_ney import distribution as ney_dist           # noqa: E402

SMOOTHINGS = {
    "laplace": laplace_dist,
    "interpolation": interp_dist,
    "ney": ney_dist,
}


def build_vocab(models):
    """从训练模型收集词表（排序保证跨进程复现；<END> 必须合法）。"""
    vocab = set()
    for model in models.values():
        for counter in model.values():
            vocab.update(counter.keys())
    vocab.discard(START)
    vocab.add(END)
    return sorted(vocab)


def generate_text(models, n, length, seed, smoothing, strategy="sample",
                  keep_end=False, candidates_mode="observed",
                  alpha=1.0, lam=0.2, D=0.75):
    """从 <START>^(n-1) 出发，按平滑后的概率分布逐字续写。

    参数：
        models   : {k: build_ngram_model(tokens, k)}，需含 1..n 阶；
        n        : 当前 N（2 或 3）；
        length   : 最多生成多少个 token（char 模式即“多少字”）；
        seed     : 随机种子，相同参数必得相同结果；
        smoothing: laplace / interpolation / ney；
        strategy : sample 按概率加权采样；argmax 取概率最大者（并列时随机）；
        keep_end : 默认 False，不把 <END> 放进候选，保证恰好生成 length 字；
        candidates_mode:
                   "observed"（默认）= 只在当前上下文见过的后继里采样，
                   未见上下文则按后缀回退；这正是原 src/generate.py 的口径，
                   生成结果连贯。"all" = 在全词表上按平滑概率采样（噪声更大）。
        alpha    : Laplace 加数（默认 1.0）；
        lam      : 插值 λ（默认 0.2）；
        D        : Kneser-Ney 折扣（默认 0.75）。

    返回：token 列表，不含 <START>/<END>。
    """
    rng = random.Random(seed)
    vocab = build_vocab(models)
    dist_fn = SMOOTHINGS[smoothing]
    # 每个公式模块只接收自己需要的超参，避免互相干扰
    if smoothing == "laplace":
        params = {"alpha": alpha}
    elif smoothing == "interpolation":
        params = {"lam": lam}
    else:
        params = {"D": D}

    context = (START,) * (n - 1)
    result = []
    for _ in range(length):
        dist = dict(dist_fn(models, context, vocab, **params))
        if not keep_end:
            dist.pop(END, None)              # 续写时要写满 length 字，不让 END 提前截断
        if not dist:
            break

        if candidates_mode == "observed":
            # 与原 src/generate.py 同口径：候选 = 该上下文见过的后继；
            # 若上下文没见过，按 KN 思路去掉最左 token 回退到低阶上下文。
            allowed = None
            ctx = context
            while True:
                counter = models[len(ctx) + 1].get(ctx)
                if counter:
                    usable = [w for w in counter
                              if w != START and (keep_end or w != END)]
                    if usable:               # 该上下文有可生成的后继才采用
                        allowed = sorted(usable)
                        break
                if not ctx:                  # 连 unigram 都没有，才退回全词表
                    break
                ctx = ctx[1:]                # 去掉最左 token，回退到低阶上下文
            if allowed is None:
                allowed = list(dist.keys())
        else:
            allowed = list(dist.keys())

        candidates = [t for t in allowed if t in dist]
        if not candidates:
            break
        weights = [dist[t] for t in candidates]
        total = sum(weights)
        if total <= 0:
            break
        weights = [w / total for w in weights]

        if strategy == "argmax":
            best = max(weights)
            tied = [t for t, w in zip(candidates, weights) if w == best]
            nxt = tied[0] if len(tied) == 1 else rng.choice(tied)
        else:
            nxt = rng.choices(candidates, weights=weights, k=1)[0]

        if nxt == END:
            break
        result.append(nxt)
        context = () if n == 1 else (context + (nxt,))[-(n - 1):]
    return result


def main():
    parser = argparse.ArgumentParser(
        description="通用 N-gram 续写生成器：Laplace / 线性插值 / Kneser-Ney")
    parser.add_argument("--data", default=str(PROJECT_ROOT / "data" / "luxun.txt"),
                        help="语料路径（UTF-8 文本），默认 data/luxun.txt")
    parser.add_argument("--mode", default="char", choices=["char", "word"],
                        help="分词模式，中文用 char（默认）")
    parser.add_argument("--ns", type=int, nargs="+", default=[2, 3],
                        help="要生成的 N，可多个；默认 2 3")
    parser.add_argument("--length", type=int, default=200,
                        help="生成字数（char 模式），默认 200")
    parser.add_argument("--seed", type=int, default=42, help="随机种子，默认 42")
    parser.add_argument("--smoothing", default="laplace",
                        choices=["laplace", "interpolation", "ney"],
                        help="平滑方法，默认 laplace")
    parser.add_argument("--strategy", default="sample", choices=["sample", "argmax"],
                        help="sample 按概率采样（默认）；argmax 取概率最大")
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="Laplace 加数 alpha，默认 1.0（即加一平滑）")
    parser.add_argument("--lambda", dest="lambdas", type=float, nargs="+",
                        default=[0.1, 0.15, 0.2],
                        help="插值 λ，可给多个值；默认 0.1 0.15 0.2")
    parser.add_argument("--discount", dest="discounts", type=float, nargs="+",
                        default=[0.75, 0.8],
                        help="Kneser-Ney 折扣 D，可给多个值；默认 0.75 0.8")
    parser.add_argument("--keep-end", action="store_true",
                        help="允许采样到 <END> 提前结束（默认关闭，保证写满 --length 字）")
    parser.add_argument("--candidates", dest="candidates_mode", default="observed",
                        choices=["observed", "all"],
                        help="候选集：observed=只在见过的后继里采样（默认，和原生成器一致，更连贯）；"
                             "all=在全词表上采样")
    parser.add_argument("--out", default=None,
                        help="输出 txt 路径；省略则只打印到终端")
    args = parser.parse_args()

    tokens = load_corpus(args.data, args.mode)
    if not tokens:
        print("语料为空，无法生成。", file=sys.stderr)
        sys.exit(1)
    max_n = max(args.ns)
    models = {k: build_ngram_model(tokens, k) for k in range(1, max_n + 1)}

    if args.smoothing == "laplace":
        param_pairs = [("alpha", a) for a in [args.alpha]]
    elif args.smoothing == "interpolation":
        param_pairs = [("lam", x) for x in args.lambdas]
    else:
        param_pairs = [("D", x) for x in args.discounts]

    lines = [
        f"语料: {Path(args.data).name} | 分词: {args.mode} | 平滑: {args.smoothing} | "
        f"生成: {args.length} 字 | 策略: {args.strategy} | 候选: {args.candidates_mode} | "
        f"seed: {args.seed} | keep_end: {args.keep_end}"
    ]
    for n in args.ns:
        for pname, pval in param_pairs:
            result = generate_text(
                models, n, args.length, args.seed, args.smoothing,
                strategy=args.strategy, keep_end=args.keep_end,
                candidates_mode=args.candidates_mode, **{pname: pval})
            lines.append("")
            lines.append(f"===== N={n} | {pname}={pval} =====")
            lines.append(detokenize(result, args.mode))

    content = "\n".join(lines) + "\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content, encoding="utf-8")
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
        print(f"已写入 {out_path}（{len(content)} 字符，sha256:{digest}）")
    else:
        print(content)


if __name__ == "__main__":
    main()
