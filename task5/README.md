# task5 —— 三种平滑公式驱动的文本续写

本目录只依赖 Python 标准库，复用了项目根目录 `src/` 里的分词与 N-gram 建模代码，
没有改动其它文件。

## 关于中文分词（重要）

我把整个项目翻了一遍（`src/`、`advance_src/`、`task2/`、`task3/`、`task4/`、
`makemore/`、`include/`、两份 zip、以及本机是否装了 jieba/pkuseg）：

- **项目里不存在中文分词库或分词代码**，也没有 jieba 之类的第三方包。
- 你之前那些“很像人话”的生成结果（`实验结果.md`、`advance汇报.md` 里的样例）
  用的就是 `src/tokenizer.py` 的 **`char` 模式**（按字切），
  证据是实验记录里写着“分词模式 char”，且 inspect 示例是 `('宝',) → '玉'` 这种单字上下文。
- 真正让我第一版结果变难看的不是分词，而是**采样候选集**：
  旧 `src/generate.py` 只在“该上下文见过的后继”里抽样，
  我第一版却在“整张词表”上抽样，于是大量罕见字被平滑概率抽了出来。
  现在 `--candidates observed`（默认）已改回旧口径，未见上下文按后缀回退，
  续写质量和你之前的结果一致；想看纯平滑分布的效果可用 `--candidates all`。

## 文件结构

```
task5/
├── README.md                       ← 本说明
├── result/                         ← 三份续写结果（不在 src 里）
│   ├── laplace.txt                 ← Laplace（N=2、N=3，各 200 字）
│   ├── interpolation.txt           ← 插值（λ=0.1/0.15/0.2 × N=2/3，各 200 字）
│   └── ney.txt                     ← Kneser-Ney（D=0.75/0.8 × N=2/3，各 200 字）
└── src/
    ├── generate.py                 ← 通用生成器（命令行入口）
    ├── smoothing_laplace.py        ← Laplace 加一平滑公式
    ├── smoothing_interpolation.py  ← 线性插值 Jelinek-Mercer 公式
    └── smoothing_ney.py            ← Kneser-Ney 公式
```

三个平滑模块都提供同一个接口：

```python
distribution(models, context, vocab, **params) -> {token: 概率}
```

`generate.py` 只负责按这个分布采样、滑动窗口并写出文件，所以换公式不用改生成器。

## 复现 result/ 里的三个 txt

在**项目根目录**（即含 `README.md`、`src/`、`data/` 的那一层）依次运行：

```bash
# 1) Laplace：默认 alpha=1.0（加一平滑）
python3 task5/src/generate.py --smoothing laplace \
    --ns 2 3 --length 200 --seed 42 \
    --out task5/result/laplace.txt

# 2) 线性插值：λ 取 0.1 / 0.15 / 0.2
python3 task5/src/generate.py --smoothing interpolation \
    --ns 2 3 --length 200 --seed 42 \
    --lambda 0.1 0.15 0.2 \
    --out task5/result/interpolation.txt

# 3) Kneser-Ney：折扣 D 取 0.75 / 0.8
python3 task5/src/generate.py --smoothing ney \
    --ns 2 3 --length 200 --seed 42 \
    --discount 0.75 0.8 \
    --out task5/result/ney.txt
```

每条命令会打印输出文件的 SHA-256 前 12 位，可用来核对是否复现：

| 文件 | sha256 前 12 位 |
|---|---|
| `laplace.txt` | `eb702176c12f` |
| `interpolation.txt` | `181fc2b65e8b` |
| `ney.txt` | `78d23f5d0bb3` |

> 哈希针对文件全文（含首行参数说明）。若只改了 `--out` 路径而参数相同，正文一致。
> 结果文件首行只写语料**文件名**（如 `luxun.txt`），不含任何本机绝对路径，可直接提交。

## 参数速查

| 参数 | 含义 | 默认值 |
|---|---|---|
| `--data` | 语料路径 | `data/luxun.txt` |
| `--mode` | `char`（中文按字，项目里没有中文按词分词）/ `word`（英文按词） | `char` |
| `--ns` | 要生成的 N，可多个 | `2 3` |
| `--length` | 生成字数 | `200` |
| `--seed` | 随机种子（相同参数必得相同结果） | `42` |
| `--smoothing` | `laplace` / `interpolation` / `ney` | `laplace` |
| `--strategy` | `sample` 按概率采样 / `argmax` 取最大概率 | `sample` |
| `--candidates` | `observed` 只在见过的后继里采样（默认，更连贯）/ `all` 全词表采样 | `observed` |
| `--alpha` | Laplace 加数（1.0 即加一） | `1.0` |
| `--lambda` | 插值 λ，可跟多个值 | `0.1 0.15 0.2` |
| `--discount` | Kneser-Ney 折扣 D，可跟多个值 | `0.75 0.8` |
| `--keep-end` | 允许采到 `<END>` 提前结束（默认关闭，保证写满字数） | 关闭 |
| `--out` | 输出 txt 路径；不写就只打印到终端 | 无 |

## 自定义实验示例

```bash
# 换语料、换种子、换 N、只用某个 λ、改用贪心（argmax）策略
python3 task5/src/generate.py --data data/hongloumeng.txt \
    --smoothing interpolation --ns 2 3 --lambda 0.3 --seed 7 \
    --strategy argmax --length 200 --out task5/result/try_custom.txt

# 看“全词表 + 平滑概率”的原始效果（会明显更散乱）
python3 task5/src/generate.py --smoothing ney --ns 3 --candidates all --length 100

# 不写文件，直接看结果
python3 task5/src/generate.py --smoothing ney --ns 3 --discount 0.9 --length 100
```

## 结果怎么看

- 三段文本均来自 `data/luxun.txt`，`char` 模式（按字），每段恰好 200 字。
- **Laplace**：加一平滑在高阶上下文里把概率摊平，局部搭配会变松，但仍能接出原文片段。
- **插值**：低阶概率兜底保留了统计规律，λ 越大越信任高阶上下文。
- **Kneser-Ney**：用“延续计数”决定未见过词的概率，局部搭配通常最连贯。

文本中偶尔出现 `A02964` 之类的字母数字，来自 `data/luxun.txt` 原文件里
“原字未收录于 Unicode”的编者注，不是程序 bug。
