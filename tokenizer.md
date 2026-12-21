# 分词器基础及简单实现
- **分词器是什么：** 分词器（Tokenizer）是大模型（LLM）的入口，负责将文本转换为模型可以理解的词元（token）。  
- **为什么需要分词器：** 本质上是因为**神经网络只能进行数学计算（矩阵运算），无法直接“看懂”人类的字符**。分词器就是连接人类自然语言与模型内部数学运算的桥梁
- **分词器的演进过程：** 本质上是从 **“规则驱动”** 走向 **“数据驱动”**，再到 **“概率建模”** 的演进过程。
## 一. 基于规则的分词
这一阶段主要解决的是中文等无空格分隔语言的切分问题，核心思想是利用词典和匹配规则。
### 1. 正向最大匹配（FMM）
**实现方式：** 从左到右扫描句子，每次尝试匹配词典中最长的词。  
**说明：** FMM简单高效，但无法处理歧义。例如“中国人”可能被切为“中国/人”或“中国人”，取决于词典和匹配顺序。逆向最大匹配（BMM）从右向左扫描，对中文的某些歧义模式效果更好。  
**示例代码：**
```python
class MaxMatchTokenizer:
    # --------------------------------------------------------------------
    # 函数：初始化
    # 参数：
    #     word_dict：词汇表
    #     max_length：词表中的最大词长
    # 返回值：None
    # --------------------------------------------------------------------
    def __init__(self, word_dict: list[str], max_length: int = 4) -> None:
        self.word_dict: set[str] = set[str](word_dict)
        self.max_length: int = max_length

    # --------------------------------------------------------------------
    # 函数：截取词进行匹配
    # 参数：
    #     text：待切分匹配输入文本
    # 返回值：切分词表
    # --------------------------------------------------------------------
    def max_matching(self, text: str) -> list[str]:
        res: list[str] = [] # 存储分词结果
        current_position: int = 0 # 当前扫描的位置
        text_length: int = len(text) # 当前输入文本长度

        # 循环处理输入文本
        while current_position < text_length:
            mathed = False # 本次是否匹配成功

            # 从最长长度开始尝试匹配
            for current_length in range(min(self.max_length, text_length - current_position), 0, -1):

                current_word = text[current_position : current_position + current_length] # 截取词

                # 判断截取的词是否在词汇表中
                if current_word in self.word_dict:
                    res.append(current_word) # 将截取的词添加到返回结果中
                    current_position += current_length # 跳过已经匹配的词
                    mathed = True # 设置匹配成功
                    break

            # 如果没有匹配成功，安装单个词进行截取。
            if not mathed:
                res.append(text[current_position])
                current_position += 1

        return res

# 使用示例
vocab = ["我们", "中国", "中国人", "人", "爱", "热爱"]
tokenizer = MaxMatchTokenizer(vocab, 3)

print(tokenizer.max_matching("我们热爱中国人"))  # ['我们', '热爱', '中国人']
```
### 2. 双向最大匹配
**实现方式：** 同时执行正向最大匹配（FMM）和反向最大匹配（BMM），根据规则（如词数最少、单字最少）选择更优结果。  
**示例代码：**
```python
# --------------------------------------------------------------------
# 函数：双向最大匹配
# 参数：
#     text：待切分匹配输入文本
#     word_dict：词汇表
#     max_length：词表中的最大词长
# 返回值：None
# --------------------------------------------------------------------
def bidirectional_mathing(text: str, word_dict: list[str], max_length: int):
    # 正向匹配
    fmm = MaxMatchTokenizer(word_dict, max_length).max_matching(text)

    # 反向匹配，反转字符串匹配，然后反转结果
    bmm = MaxMatchTokenizer(word_dict, max_length).max_matching(text[::-1])
    bmm = [w[::-1] for w in bmm][::-1]

    # 词数少优先
    if len(fmm) != len(bmm):
        return fmm if len(fmm) < len(bmm) else bmm

    # 词数相同，单字少优先
    fmm_single = sum(1 for w in fmm if len(w) == 1)
    bmm_single = sum(1 for w in bmm if len(w) == 1)

    return fmm if fmm_single <= bmm_single else bmm

# 使用示例
vocab = ["我们", "中国", "中国人", "人", "爱", "热爱"]
res = bidirectional_mathing("我们热爱中国人", vocab, 3)

print(res)  # ['我们', '热爱', '中国人']
```
## 二. 基于统计的子词分词
大模型面临开放词表问题，子词分词（Subword Tokenization）成为标准方案。核心思想是将词拆分为更小的、有意义的片段，平衡词表大小与表达能力的矛盾。
### 1. 字节对编码（Byte Pair Encoding，BPE）
BPE 是子词分词的奠基性算法，由 Sennrich 等人于 2016 年提出。其核心思想是“自底向上”的构建，通过不断合并语料中出现频率最高的相邻字符对，最终生成一个固定大小的子词词表。
#### 1.1. 核心原理
通过自底向上的方式，不断合并训练语料中出现频率最高的相邻符号对，直到达到预设的词汇表大小。
1) **初始化基础词汇表：** 将语料中的所有单词拆分为最小单元（通常是单个字符或字节），作为初始词汇表。
2) **统计相邻符号对频率：** 扫描语料，统计所有相邻符号对（如 ('t', 'h')）的出现频次。
3) **贪心合并最高频符号对：** 找出频次最高的符号对，将其合并为一个新符号（如 ('t', 'h') 合并为 th），并加入词汇表。
4) **迭代更新：** 用新符号替换语料中原有的符号对，重复步骤 2 和 3，直到词汇表达到目标大小或达到设定的合并次数。
#### 1.2. 实现细节
##### 1.2.1. 字节级 BPE（Byte-Level BPE, BBPE）
现代大模型通常不直接以 Unicode 字符作为初始词汇，而是以 **256 个 UTF-8 字节** 作为基础词汇表。
- **零 OOV 保证：** 任何语言、表情符号（Emoji）或特殊字符都可以无损地转换为字节序列，彻底解决了未登录词问题。
- **字节保真度：** 在处理代码、URL 或混合语言文本时，能够完美保留原始文本的所有信息，确保解码时能 100% 还原。
##### 1.2.2. 词边界标记（Word Boundary Marker）
为了防止 BPE 算法跨越单词边界进行错误合并（例如把 "low" 和 "er" 合并成 "lower" 时，把 "new" 和 "est" 错误合并），通常会在每个单词末尾添加一个特殊的边界标记。
- 常见标记为 **\</w>** 或 **_**
- 在 GPT-2 的实现中，前导空格被映射为特殊字符 `Ġ（U+0120）`，从而让模型能区分单词内部的空格和单词边界的空格。
##### 1.2.3. 预分词（Pre-tokenization）
在正式进行 BPE 合并前，通常会使用正则表达式对文本进行初步切分，以保留基本的语言结构。
- 例如，将文本按字母、数字、标点符号、空格等类别进行初步分割，防止 BPE 合并跨越不同的字符类别（如防止将数字和字母强行合并）。
##### 1.2.4. 特殊 Token（Special Tokens）
除了普通的子词，词汇表中还会预留一批不参与正常分词的特殊 Token，用于承载控制信息：
- **BOS / EOS：** 标记序列的开始与结束。
- **PAD：** 批量训练时用于补齐不同长度的序列。
- **UNK：** 未知 Token（在字节级 BPE 中基本用不上）。
- **角色标记：** 如对话模板中的 `<|user|>`、`<|assistant|>` 等。
#### 1.3. 代价与局限性
在实际应用中，BPE 并非完美无缺，存在以下需要注意的代价：
- **数字被拆碎：** 很多分词器会将长数字（如 "1234567"）逐个字符切开，导致模型在做算术或比大小时需要额外的计算资源，这是大模型数学能力较弱的一个隐藏原因。
- **语言间的不公平：** 字节级 BPE 对拉丁字母（如英文）非常友好，但对汉字、Emoji 等多字节字符不够友好，同一句话在不同语言下消耗的 Token 数量差异巨大，导致 API 调用成本不均。
- **缺乏语义感知：** 完全基于频率，可能导致违背语义的合并。例如，如果 "th" 出现频率极高，可能会优先于 "ing" 被合并，导致 "playing" 被切分为 ["pl", "ay", "ing"] 而非更合理的 ["play", "ing"]。
- **贪心策略的次优解：** 由于每一步都只看当前最高频，无法回溯，最终词表可能不是全局最优的。
- **不可逆性：** 分词后的序列通常无法完美还原原始文本（除非保留额外信息），这对某些生成任务可能有影响。
#### 1.4. 简易代码实现
```python
import json
import re
from collections import Counter, defaultdict

class BPETokenizer:
    # 预分词正则：分别匹配英文缩写、带前导空格的词、标点、空白
    _RE_SPLIT: re.Pattern[str] = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?[^\s\w]+|\s+(?!\S)|\s+""")

    # 字节回退符号的正则（用于解码）
    _RE_BYTE: re.Pattern[str] = re.compile(r'((?:<0x[0-9A-F]{2}>)+)')

    # 前导空格标记
    _PRE_SPACE_MASK: str = "Ġ"

    # 词尾标记
    _WORD_END_MASK: str = "</w>"
  
    # 编码格式
    _ENCODE_FORMAT: str = "utf-8"

    # --------------------------------------------------------------------
    # 函数：初始化
    # 参数：
    #     byte_fallback：控制未登录词处理方式
    # 返回值：None
    # --------------------------------------------------------------------
    def __init__(self, byte_fallback: bool = True):
        self.byte_fallback: bool = byte_fallback
  
        # 词汇表（token -> id）
        self.token_to_id: dict[str, int] = {}

        # 词汇表（id -> token）
        self.id_to_token: dict[int, str] = {}

        # 合并规则：(a, b) -> new_token，插入顺序即优先级
        self.merges: dict[tuple[str, str], str] = {}

        # 合并优先级：pair -> rank（数字越小优先级越高）
        self.merge_ranks: dict[tuple[str, str], int] = {}

        # 特殊token
        self.special_tokens: dict[str, int] = {}

    # --------------------------------------------------------------------
    # 函数：词表大小
    # 参数：
    # 返回值：词表大小
    # --------------------------------------------------------------------
    def __len__(self):
        return len(self.token_to_id)

    # --------------------------------------------------------------------
    # 函数：预分词，通过正则式按空格与标点切分，并保留空白信息
    # 参数：
    #     text：待切分文本
    # 返回值：切词结果列表
    # --------------------------------------------------------------------
    def __pre_tokenize(self, text: str) -> list[str]:
        return self._RE_SPLIT.findall(text)

    # --------------------------------------------------------------------
    # 函数：把词块拆成初始符号序列（字符级 + 词尾标记）
    # 参数：
    #     word：待处理词块
    # 返回值：切词结果列表
    # --------------------------------------------------------------------
    def __word_to_symbols(self, word: str) -> tuple[str, ...]:
        symbol_list: list[str] = []
        if word.startswith(" "):
            # 前导空格使用Ġ表示，为了便于解码还原
            symbol_list.append(self._PRE_SPACE_MASK)
            symbol_list.extend(word[1:])
        else:
            symbol_list.extend(word)

        if symbol_list:
            symbol_list.append(self._WORD_END_MASK)

        return tuple(symbol_list)

    # --------------------------------------------------------------------
    # 函数：字节回退，把不在词表中的符号拆成 <0xNN>
    # 参数：
    #     symbols: 符号列表
    # 返回值：字符
    # --------------------------------------------------------------------
    def __apply_byte_fallback(self, symbols: list[str]) -> list[str]:
        out: list[str] = []
        for s in symbols:
            if s in (self._PRE_SPACE_MASK, self._WORD_END_MASK) or s in self.token_to_id:
                out.append(s)
                continue

            for b in s.encode(self._ENCODE_FORMAT):
                out.append(f"<0x{b:02X}>")

        return out
  
    # --------------------------------------------------------------------
    # 函数：解码辅助
    # 参数：
    #     text: 输入文本
    # 返回值：原始字符串
    # --------------------------------------------------------------------
    def __decode_byte_fallback(self, text: str) -> str:
        def replacer(m: re.Match):
            hexes = re.findall(r'<0x([0-9A-F]{2})>', m.group(0))
            return bytes(int(h, 16) for h in hexes).decode(self._ENCODE_FORMAT, errors="replace")

        return self._RE_BYTE.sub(replacer, text)

    # --------------------------------------------------------------------
    # 函数：对单个词块做 BPE 合并，返回 token 字符串列表
    # 参数：
    #     word: 词块
    # 返回值：token 字符串列表
    # --------------------------------------------------------------------
    def __encode_word(self, word: str) -> list[str]:
        symbols = list(self.__word_to_symbols(word))
  
        # 先处理未知字符：若某符号不在词表且启用字节回退，拆成字节符号
        if self.byte_fallback:
            symbols = self.__apply_byte_fallback(symbols)

        # 循环合并：每次找 rank 最小的可合并 pair
        while len(symbols) > 1:
            best_pair = None
            best_rank = None

            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair

            if best_pair is None:
                break

            # 合并所有出现的 best_pair（注意：一次只合并 rank 最小的那种，与训练时"按顺序合并"语义一致）
            merged = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == best_pair:
                    merged.append(self.merges[best_pair])
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged

        return symbols

    # --------------------------------------------------------------------
    # 函数：训练BPE模型
    # 参数：
    #     corpus: 训练语料（纯文本）
    #     vocab_size: 目标词表大小（含特殊 token）
    #     special_tokens: 特殊 token 列表，如 ['<pad>', '<eos>']
    #     verbose：是否打印进度
    # 返回值：None
    # --------------------------------------------------------------------
    def train(self, corpus: str, vocab_size: int, special_tokens: list[str] | None = None, verbose: bool = False) -> None:
        special_tokens = special_tokens or []
        self.special_tokens = {}

        # 预分词和词频统计
        word_frequency = Counter(self.__pre_tokenize(corpus))
  
        # 词块 -> 初始符合序列（带频次），相同符号序列的词块合并，减少冗余
        symbol_frequency: Counter[tuple[str, ...]] = Counter()
        for w, f in word_frequency.items():
            ss = self.__word_to_symbols(w)
            if ss:
                symbol_frequency[ss] += f

        # 初始符号集合：所有出现的单符号 + 前导空格替换符 + 词尾标记符（后两者确保存在）
        initial_symbols: set[str] = {self._PRE_SPACE_MASK, self._WORD_END_MASK}
        for ss in symbol_frequency:
            initial_symbols.update(ss)

        # 字节回退符号全集
        byte_symbols: set[str] = ({f"<0x{b:02X}>" for b in range(256)} if self.byte_fallback else set())

        # 分配 id：特殊 token 优先
        idx = 0
        for t in special_tokens:
            if t in self.token_to_id:
                continue

            self.special_tokens[t] = idx
            self.token_to_id[t] = idx
            self.id_to_token[idx] = t
            idx += 1

        # 剩余初始符号按字典序（可复现）
        for s in (sorted(initial_symbols) + sorted(byte_symbols - initial_symbols)):
            if s not in self.token_to_id:
                self.token_to_id[s] = idx
                self.id_to_token[idx] = s
                idx += 1

        # 打印当前词汇表大小
        if verbose:
            print(f"initial vocabulary size = {idx}")

        if vocab_size <= len(self.token_to_id):
            raise ValueError(f"Target vocabulary size ({vocab_size}) must be greater than the initial vocabulary size ({len(self.token_to_id)})!")

        # 构建 pair 计数（按词频加权）+ pair -> 词索引反向表
        words: list[list[str]] = [list(s) for s in symbol_frequency]
        freqs: list[int] = [symbol_frequency[s] for s in symbol_frequency]

        pair_counts: dict[tuple[str, str], int] = defaultdict(int)
        pair_to_words: dict[tuple[str, str], set[int]] = defaultdict(set)

        for wi, w in enumerate(words):
            f = freqs[wi]
            for i in range(len(w) - 1):
                p = (w[i], w[i + 1])
                pair_counts[p] += f
                pair_to_words[p].add(wi)

        # 迭代合并
        merge_rank = 0
        while idx < vocab_size:
            if not pair_counts:
                break

            # 频率最高，平局按 pair 字典序
            best_pair, best_freq = max(pair_counts.items(), key = lambda kv: (kv[1], kv[0]))

            # 如果频率过低，则放弃合并
            if best_freq < 2:
                break

            new_token = best_pair[0] + best_pair[1]
            if new_token not in self.token_to_id:
                self.token_to_id[new_token] = idx
                self.id_to_token[idx] = new_token
                idx += 1

            self.merges[best_pair] = new_token
            self.merge_ranks[best_pair] = merge_rank
            merge_rank += 1

            # 增量更新受影响词块
            affected_words = list(pair_to_words.get(best_pair, ()))
            for wi in affected_words:
                w = words[wi]
                f = freqs[wi]

                # 移除该词块旧 pair 的计数
                for i in range(len(w) - 1):
                    p = (w[i], w[i + 1])
                    pair_counts[p] -= f

                    # 计数小于等于零，则清除
                    if pair_counts[p] <= 0:
                        pair_counts.pop(p, None)
                        pair_to_words.pop(p, None)

                # 执行合并
                new_word = []
                i = 0
                while i < len(w):
                    if i < len(w) - 1 and (w[i], w[i + 1]) == best_pair:
                        new_word.append(new_token)
                        i += 2
                    else:
                        new_word.append(w[i])
                        i += 1
                words[wi] = new_word
  
                # 新增 pair 计数
                for i in range(len(new_word) - 1):
                    p = (new_word[i], new_word[i + 1])
                    pair_counts[p] += f
                    pair_to_words[p].add(wi)

            if verbose and (merge_rank % 10 == 0):
                print(f"merge #{merge_rank}: {best_pair} -> {new_token!r} (freq = {best_freq})")

        if verbose:
            print(f"final vocabulary size = {len(self.token_to_id)}")
            print(f"merge rules = {len(self.merges)}")

    # --------------------------------------------------------------------
    # 函数：编码文本
    # 参数：
    #     text: 输入文本
    #     add_special_tokens: 是否添加特殊 token 列表
    # 返回值：token id 列表
    # --------------------------------------------------------------------
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []

        # 特殊 token 需要先被保护（简单处理：按字符串直接匹配）
        if add_special_tokens and '<s>' in self.special_tokens:
            ids.append(self.special_tokens['<s>'])

        for token in self.tokenize(text):
            tid = self.token_to_id.get(token)
            if tid is None:
                raise KeyError(f"Token {token!r} not in vocabulary")

            ids.append(tid)

        if add_special_tokens and '</s>' in self.special_tokens:
            ids.append(self.special_tokens['</s>'])

        return ids

    # --------------------------------------------------------------------
    # 函数：编码文本
    # 参数：
    #     text: 输入文本
    # 返回值：token 字符串列表
    # --------------------------------------------------------------------
    def tokenize(self, text: str) -> list[str]:
        tokens: list[str] = []

        for word in self.__pre_tokenize(text):
            tokens.extend(self.__encode_word(word))

        return tokens

    # --------------------------------------------------------------------
    # 函数：解码
    # 参数：
    #     ids: token is列表
    #     skip_special_tokens: 是否跳过特殊词元
    # 返回值：解码后字符串
    # --------------------------------------------------------------------
    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        parts: list[str] = []

        for tid in ids:
            tok = self.id_to_token.get(tid)
            if tok is None:
                continue

            if skip_special_tokens and tok in self.special_tokens:
                continue

            parts.append(tok)

        text = "".join(parts)

        # 还原字节回退
        if self.byte_fallback:
            text = self.__decode_byte_fallback(text)

        # </w> 只是词尾标记，不产生字符
        text = text.replace(self._WORD_END_MASK, "")

        # Ġ 表示前导空格
        text = text.replace(self._PRE_SPACE_MASK, " ")

        return text


    # --------------------------------------------------------------------
    # 函数：保存分词结果
    # 参数：
    #     path: 保存路径
    # 返回值：解码后字符串
    # --------------------------------------------------------------------
    def save(self, path: str) -> None:
        data = {
            "vocab": self.token_to_id,
            "merges": [[list(k), v] for k, v in self.merges.items()],
            "special_tokens": self.special_tokens,
            "byte_fallback": self.byte_fallback,
        }

        with open(file = path, mode = "w", encoding = self._ENCODE_FORMAT) as f:
            json.dump(obj = data, fp = f, ensure_ascii = False, indent = 2)

    # --------------------------------------------------------------------
    # 函数：加载分词结果
    # 参数：
    #     path: 保存路径
    # 返回值：解码后字符串
    # --------------------------------------------------------------------
    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(file = path, mode = "r", encoding = "utf-8") as f:
            data = json.load(f)

        tok = cls(byte_fallback = data["byte_fallback"])
        tok.token_to_id = {k: int(v) for k, v in data["vocab"].items()}
        tok.id_to_token = {int(v): k for k, v in tok.token_to_id.items()}
        tok.special_tokens = data["special_tokens"]
        tok.merges = {tuple(k): v for k, v in data["merges"]}

        # 重建 merge_ranks（按保存顺序）
        tok.merge_ranks = {pair: i for i, pair in enumerate(tok.merges.keys())}

        return tok

  
  

# 一个小的多语言语料
corpus = (
    "低低低低低低 低低低低 低低低 low low lower lowest new newer newest "
    "the quick brown fox jumps over the lazy dog. "
    "the quick brown fox is quick. the lazy dog is lazy. "
    "我爱自然语言处理。自然语言处理很有趣。机器学习是人工智能的分支。 "
    "Hello world! Hello there. This is a test of the BPE tokenizer. "
    "Tokenization is important for large language models. "
    "Unicode test: café naïve résumé 日本語 中文 Emoji 😀🎉"
)

tokenizer = BPETokenizer(byte_fallback = True)

tokenizer.train(
    corpus,
    vocab_size = 500,
    special_tokens = ["<pad>", "<s>", "</s>", "<unk>"],
    verbose = True,
)

print(f"\n最终词表大小: {len(tokenizer)}")
print(f"合并规则数: {len(tokenizer.merges)}")

# 编码 / 解码测试
test_texts = [
    "the quick brown fox",
    "低低低 low lower newest",
    "我爱自然语言处理",
    "Unknown chars: ξψζ 日本語 Emoji 😀",
    "café naïve",
    "Hello world! 我爱自然语言处理 😀",
    "  leading and trailing  ",
    "a,b;c.d!e?f",
]

ok = True
for text in test_texts:
    tokens = tokenizer.tokenize(text)
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)

    print(f"\n原文 : {text!r}")
    print(f"tokens: {tokens}")
    print(f"ids   : {ids}")
    print(f"解码 : {decoded!r}")

    # 验证往返（允许尾部空白差异）
    if decoded != text:
        ok = False
        print("[!] 往返失败")

print("\n往返全部通过 ✓" if ok else "\n往返存在失败 ✗")

# 保存 / 加载测试
tokenizer.save("/mnt/workspace/bpe_tokenizer.json")
loaded = BPETokenizer.load("/mnt/workspace/bpe_tokenizer.json")
test = "Hello world! 我爱自然语言处理 😀"
assert loaded.encode(test) == tokenizer.encode(test)
assert loaded.decode(loaded.encode(test)) == tokenizer.decode(tokenizer.encode(test))

print("\n[OK] 保存/加载一致性验证通过")
```
### 2. WordPiece
WordPiece 是 Google 提出的一种子词切分算法，广泛应用于 BERT 等自然语言处理模型中。它通过统计方法将单词拆分为更小的语义单元，有效解决了传统分词方法面临的未登录词（OOV）问题。
#### 2.1. 核心原理
WordPiece 的核心思想是基于**最大化语言模型的似然增益**来选择子词合并，而非单纯的频率统计。其训练过程同样采用自底向上的贪心算法，具体步骤如下：
1) **初始化词表：** 从语料中提取所有单个字符作为基础词汇表，并包含特殊标记（如 `[UNK]`）。
2) **构建初始语言模型：** 使用当前词汇表对语料进行分词，计算每个字符或子词的似然概率。
3) **计算合并收益：** 遍历所有相邻符号对，计算将它们合并为一个新符号后，语料整体似然概率的提升值（即似然增益）。
4) **选择最优合并：** 选取使似然增益最大的符号对进行合并，加入词表。
5) **迭代更新：** 重复步骤 3 和 4，直到词汇表达到目标大小。
#### 2.2. 实现细节
##### 2.2.1. 似然增益评分函数
WordPiece 在决定合并哪一对符号时，使用了一个评分函数来衡量合并后的收益。常见的评分公式（如 TensorFlow Text 中的实现）为：
$$
score(a,b)=\frac{freq(a,b)}{freq(a)×freq(b)}
$$
其中，$freq(a,b)$ 是符号 $a$ 和 $b$ 相邻出现的次数， $freq(a)$ 和 $freq(b)$ 分别是它们各自独立出现的总次数。这个公式实际上是点间互信息（PMI）的变体，旨在选择那些“经常在一起且各自不太常见”的符号进行合并，从而最大化语言模型的似然提升。
##### 2.2.2. 词内标记（Intra-word Marker）
为了区分词首子词和词内/词尾子词，WordPiece 引入了特殊的前缀标记 `##`。
- 在初始化阶段，单词的第一个字符不加前缀，后续字符均加上 `##` 前缀（例如 "word" 变为 `w`, `##o`, `##r`, `##d`）。
- 在分词时，如果子词出现在词首，则不带 `##`；如果出现在词中或词尾，则必须带 `##` 前缀（例如 "unaffable" 可能被切分为 `un`, `##aff`, `##able`）。
##### 2.2.3. 最长匹配分词（Longest Match First）
在编码（推理）阶段，WordPiece 采用确定性的最长匹配策略：
- 对于给定的预分词（单词），从词首开始，在词表中寻找最长的匹配子词。
- 如果剩余部分无法匹配任何子词，则回退到 `[UNK]` 标记（通常通过保证字符级覆盖来避免）。
- 这种确定性策略使得推理速度很快，但牺牲了类似 Unigram 的概率采样多样性。
##### 2.2.4. 特殊 Token（Special Tokens）
WordPiece 词表中通常包含以下用于下游任务的控制标记：
- **[CLS]：** 用于分类任务的起始标记。
- **[SEP]：** 用于分隔不同句子或段落的标记。
- **[UNK]：** 未知词标记，当遇到词表中不存在的字符序列时使用。
- **[MASK]：** 掩码标记，用于 BERT 的掩码语言模型（MLM）预训练任务3。
#### 2.3. 代价与局限性
- **训练计算成本略高：** 相比于 BPE 的纯频次统计，WordPiece 需要为每个候选对计算似然增益得分，虽然可以近似实现，但计算复杂度仍稍高。
- **依赖预分词处理：** 对于中文、日文等非空格分隔的语言，WordPiece 必须先进行基于字符或词典的预分词处理，才能应用其算法，处理灵活性不如字节级 BPE。
- **语义边界断裂问题：** 在命名实体识别（NER）等需要精确边界判断的任务中，WordPiece 的子词分割机制可能会将完整的实体（如 "New York"）切分为碎片（如 "New" 和 "##York"），导致模型需要额外学习如何重组这些碎片，影响性能。
- **缺乏概率多样性：** 由于采用确定性的最长匹配策略，同一个词总是被切分为相同的结果，无法像 Unigram 那样通过概率采样提供数据增强效果。
#### 2.4. 简易代码实现
```python
import heapq
import re
import json
from collections import Counter, defaultdict

class WordPieceTokenizer:
    # 子词前缀标记（BERT 约定）
    _SUBWORD_PREFIX: str = "##"

    # 前导空格标记（GPT-2 / RoBERTa 风格，便于无损还原空格）
    _PRE_SPACE_MARK: str = "Ġ"

    # 预分词正则：分别匹配英文缩写、带前导空格的词、标点、空白
    _RE_SPLIT: re.Pattern[str] = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?[^\s\w]+|\s+(?!\S)|\s+""")

    # 字节回退符号的正则（用于解码）
    _RE_BYTE: re.Pattern[str] = re.compile(r'((?:<0x[0-9A-F]{2}>)+)')

    # 编码格式
    _ENCODE_FORMAT: str = "utf-8"

    # --------------------------------------------------------------------
    # 函数：初始化
    # 参数：
    #     byte_fallback: 未登录字符是否回退到字节级 <0xNN>
    #     max_input_chars_per_word: 单词语长度上限，超过直接走字节回退（防 O(n^2)）
    #     unk_token: 关闭 byte_fallback 时使用的未知 token
    # 返回值：None
    # --------------------------------------------------------------------
    def __init__(self, byte_fallback: bool = True, max_input_chars_per_word: int = 100, unk_token: str = "[UNK]"):
        self.byte_fallback: bool = byte_fallback
        self.max_input_chars_per_word: int = max_input_chars_per_word
        self.unk_token: str = unk_token

        # token 字符串 -> id
        self.token_to_id: dict[str, int] = {}

        # id -> token 字符串
        self.id_to_token: dict[int, str] = {}

        # 合并规则：(a, b) -> new_token
        self.merges: dict[tuple[str, str], str] = {}

        # 每个 token 的分数（用于训练，编码时不需要）
        self.token_scores: dict[str, float] = {}

        # 特殊 token
        self.special_tokens: dict[str, int] = {}

    # --------------------------------------------------------------------
    # 函数：词表大小
    # 参数：
    # 返回值：词表大小
    # --------------------------------------------------------------------
    def __len__(self):
        return len(self.token_to_id)

    # --------------------------------------------------------------------
    # 函数：预分词，按空白和标点切分
    # 参数：
    # 返回值：分词后字符列表
    # --------------------------------------------------------------------
    def __pre_tokenize(self, text: str) -> list[str]:
        return self._RE_SPLIT.findall(text)

    # --------------------------------------------------------------------
    # 函数：把词块拆成字符级序列。
    # 参数：
    #     word: 待拆分词块
    # 返回值：分词后字符列表
    # --------------------------------------------------------------------
    def __word_to_chars(self, word: str) -> list[str]:
        return [self._PRE_SPACE_MARK, *word[1:]] if word.startswith(" ") else list(word)

    # --------------------------------------------------------------------
    # 函数：把词块拆成初始符号序列。
    # 参数：
    #     word: 待拆分词块
    # 返回值：分词后字符列表
    # --------------------------------------------------------------------
    def __word_to_symbols(self, word: str) -> tuple[str, ...]:
        """
        规则：
          - 前导空格用 Ġ 表示（放在第一个符号前）
          - 第一个符号无前缀
          - 后续字符每个都加 "##" 前缀

        例如：
          'playing'  -> ('p', '##l', '##a', '##y', '##i', '##n', '##g')
          ' hello'   -> ('Ġ', '##h', '##e', '##l', '##l', '##o')
        """
        chars = self.__word_to_chars(word)
        if not chars:
            return ()

        # 第一个符号原样保留，其余加 ## 前缀
        return tuple([chars[0]] + [self._SUBWORD_PREFIX + c for c in chars[1:]])


    # --------------------------------------------------------------------
    # 函数：字节回退
    # 参数：
    #     chars: 需要回退的字符列表
    # 返回值：处理完成后的列表
    # --------------------------------------------------------------------
    def __apply_byte_fallback(self, chars: list[str]) -> list[str]:
        """
        把字符序列拆成字节符号 <0xNN>

        规则：
          - Ġ 若在词表里直接保留（不拆），否则拆成空格的 UTF-8 字节
          - 字符若在词表里直接保留（避免不必要拆字节）
          - 否则逐字节拆成 <0xNN>
        """
        if not self.byte_fallback:
            return [self.unk_token]

        # 惰性计算
        space_bytes = None
        result: list[str] = []
        for ch in chars:
            # Ġ 是前导空格标记，本身不在词表里时转成空格字节
            if ch == self._PRE_SPACE_MARK:
                if self._PRE_SPACE_MARK in self.token_to_id:
                    result.append(self._PRE_SPACE_MARK)
                else:
                    if space_bytes is None:
                        space_bytes = [f"<0x{b:02X}>" for b in " ".encode(self._ENCODE_FORMAT)]
                    result.extend(space_bytes)
                continue

            if ch in self.token_to_id:
                result.append(ch)
            else:
                for b in ch.encode(self._ENCODE_FORMAT):
                    result.append(f"<0x{b:02X}>")

        return result


    # --------------------------------------------------------------------
    # 函数：字节回退
    # 参数：
    #     chars: 需要回退的字符列表
    # 返回值：处理完成后的列表
    # --------------------------------------------------------------------
    def __decode_byte_fallback(self, text: str) -> str:
        def replacer(m: re.Match):
            hexes = re.findall(r'<0x([0-9A-F]{2})>', m.group(0))
            return bytes(int(h, 16) for h in hexes).decode(self._ENCODE_FORMAT, errors="replace")

        return self._RE_BYTE.sub(replacer, text)

    # --------------------------------------------------------------------
    # 函数：编码：最长匹配优先（Greedy Longest-Match-First）
    # 参数：
    #     word: 待拆编码词块
    # 返回值：编码后词块列表
    # --------------------------------------------------------------------
    def __encode_word(self, word: str) -> list[str]:
        """
        对单个词块做 WordPiece 切分：贪心最长匹配。

        从左往右，每次尝试匹配尽可能长的子串；若某位置任何长度都匹配不上，
        整词走字节回退（保证无损）。
        """
        chars = self.__word_to_chars(word)
        if not chars:
            return []

        # 超长词直接回退到字节级（防 O(n^2) 最坏情况）
        if len(chars) > self.max_input_chars_per_word:
            return self.__apply_byte_fallback(chars)

        result: list[str] = []
        start = 0
        n = len(chars)

        while start < n:
            end = n
            cur_substr: str | None = None

            # 从最长开始尝试
            while start < end:
                substr = "".join(chars[start:end])
                if start > 0:
                    substr = self._SUBWORD_PREFIX + substr

                if substr in self.token_to_id:
                    cur_substr = substr
                    break

                end -= 1

            if cur_substr is None:

                # 该位置任何长度都匹配不上 -> 整个词字节回退
                return self.__apply_byte_fallback(chars)

            result.append(cur_substr)
            start = end

        return result

    # --------------------------------------------------------------------
    # 函数：训练 WordPiece 模型。
    # 参数：
    #     corpus: 训练语料
    #     vocab_size: 目标词表大小（含特殊 token）
    #     special_tokens: 特殊 token 列表
    #     verbose: 是否打印进度
    # 返回值：分词后字符列表
    # --------------------------------------------------------------------
    def train(self, corpus: str, vocab_size: int, special_tokens: list[str] | None = None, verbose: bool = False) -> None:
        """
        算法：
          1. 统计词块频率 → 初始符号序列
          2. 初始化词表（特殊 token + 所有初始符号 + 字节符号）
          3. 循环：找到 score 最高的 pair → 合并 → 增量更新受影响的词块，用堆维护候选 pair，score 变化时惰性更新
        """
        special_tokens = special_tokens or []
        self.special_tokens = {}
        self.token_to_id = {}
        self.id_to_token = {}
        self.merges = {}
        self.token_scores = {}

        # 预分词 + 词频统计
        word_frequncry = Counter(self.__pre_tokenize(corpus))

        # 词块 -> 初始符号序列，合并相同序列
        symbol_frequncry: Counter = Counter()
        for w, f in word_frequncry.items():
            ss = self.__word_to_symbols(w)
            if ss:
                symbol_frequncry[ss] += f

        # 收集初始符号（所有出现的字符）
        initial_symbols: set[str] = set()
        for symbols in symbol_frequncry:
            initial_symbols.update(symbols)

        # 字节回退符号
        byte_symbols: set[str] = ({f"<0x{b:02X}>" for b in range(256)} if self.byte_fallback else set())

        # 初始化词表
        idx = 0

        # 特殊 token
        for tok in special_tokens:
            self.special_tokens[tok] = idx
            self.token_to_id[tok] = idx
            self.id_to_token[idx] = tok
            idx += 1
  
        for sym in sorted(initial_symbols) + sorted(byte_symbols - initial_symbols):
            if sym not in self.token_to_id:
                self.token_to_id[sym] = idx
                self.id_to_token[idx] = sym
                idx += 1

        if verbose:
            print(f"initial vocabulary size: {idx}")

        if vocab_size <= idx:
            raise ValueError(f"target vocabulary ({vocab_size}) must be greater than the initial vocabulary size ({idx})")

        # 构建词块列表与 pair 频率表
        words: list[list[str]] = []
        freqs: list[int] = []
        for s, f in symbol_frequncry.items():
            words.append(list(s))
            freqs.append(f)

        # 统计单个 token 的总频次（用于计算 score）
        token_freq: Counter = Counter()
        for w, f in zip(words, freqs):
            for tok in w:
                token_freq[tok] += f

        # pair 频率 & pair -> 词块索引集合
        pair_counts: dict[tuple[str, str], int] = defaultdict(int)
        pair_to_words: dict[tuple[str, str], set] = defaultdict(set)
        for wi, w in enumerate(words):
            for i in range(len(w) - 1):
                p = (w[i], w[i + 1])
                pair_counts[p] += freqs[wi]
                pair_to_words[p].add(wi)

        # score 计算函数
        def calc_score(pair: tuple[str, str], pair_freq: int) -> float:
            """
            WordPiece 合并分数：
            freq(ab) / (freq(a) * freq(b))
            """
            fa = token_freq.get(pair[0], 0)
            fb = token_freq.get(pair[1], 0)
            if fa == 0 or fb == 0:
                return 0.0

            return pair_freq / (fa * fb)

        # 堆驱动的迭代合并
        # 堆元素: (-score, -pair_freq, pair)
        # 惰性策略：pair 频率变化时不更新堆内元素，弹出时校验后重推
        heap: list[tuple[float, int, tuple[str, str]]] = []
        for p, f in pair_counts.items():
            if f >= 2:
                heapq.heappush(heap, (-calc_score(p, f), -f, p))

        # 迭代合并
        merge_count = 0
        while idx < vocab_size and heap:
            neg_score, neg_freq, pair = heapq.heappop(heap)

            # 惰性校验：堆中记录的频率必须与当前一致，否则丢弃
            cur_freq = pair_counts.get(pair, 0)
            if cur_freq < 2 or cur_freq != -neg_freq:

                # 如果 pair 仍然有效但频率变了，重新计算并推回
                if cur_freq >= 2:
                    heapq.heappush(heap, (-calc_score(pair, cur_freq), -cur_freq, pair))
                continue

            # 确认当前最优
            best_pair = pair
            best_score = -neg_score

            # 构造新 token
            new_token = best_pair[0] + best_pair[1]

            # 新 token 去掉可能重复的 ## 前缀：('##l','##o') -> '##lo'
            if new_token.startswith(self._SUBWORD_PREFIX + self._SUBWORD_PREFIX):
                new_token = new_token[len(self._SUBWORD_PREFIX):]

            # 写入模型
            self.merges[best_pair] = new_token
            self.token_scores[new_token] = best_score
            self.token_to_id[new_token] = idx
            self.id_to_token[idx] = new_token
            idx += 1
            merge_count += 1

            # 增量更新受影响的词块
            affected = list(pair_to_words.pop(best_pair, set()))

            # 先移除受影响的词块贡献的所有旧 pair，再重算，避免重复计数
            affected_pairs: set[tuple[str, str]] = set()
            for w_idx in affected:
                w = words[w_idx]

                # 标记哪些旧 pair 需要扣减
                for i in range(len(w) - 1):
                    affected_pairs.add((w[i], w[i + 1]))

            # 扣减受影响词块的所有旧 pair 贡献
            for w_idx in affected:
                w = words[w_idx]
                freq = freqs[w_idx]

                # 移除旧 pair 计数
                for i in range(len(w) - 1):
                    p = (w[i], w[i + 1])
                    pair_counts[p] -= freq
                    if pair_counts[p] <= 0:
                        pair_counts.pop(p, None)
                        pair_to_words.pop(p, None)

            # 执行合并 + 重建新 pair
            for w_idx in affected:
                w = words[w_idx]
                freq = freqs[w_idx]

                new_w = []
                i = 0
                while i < len(w):
                    if i < len(w) - 1 and (w[i], w[i + 1]) == best_pair:
                        new_w.append(new_token)

                        # 更新 token_freq：被合并的两个 token 各减去 freq，新 token 增加 freq
                        token_freq[best_pair[0]] -= freq
                        token_freq[best_pair[1]] -= freq
                        token_freq[new_token] += freq
                        i += 2
                    else:
                        new_w.append(w[i])
                        i += 1

                words[w_idx] = new_w

                # 重新统计新 pair
                for i in range(len(new_w) - 1):
                    p = (new_w[i], new_w[i + 1])
                    pair_counts[p] += freq
                    pair_to_words[p].add(w_idx)

            # 把受影响的 pair 重新推入堆（包含新产生的 pair 和频率被扣减但可能仍有剩余频率的 pair）
            pushed: set[tuple[str, str]] = set()
            for p in affected_pairs:
                f = pair_counts.get(p, 0)
                if f >= 2 and p not in pushed:
                    heapq.heappush(heap, (-calc_score(p, f), -f, p))
                    pushed.add(p)

            # 新 token 相关 pair 也需入堆
            for w_idx in affected:
                w = words[w_idx]
                for i in range(len(w) - 1):
                    p = (w[i], w[i + 1])
                    if p in pushed:
                        continue

                    f = pair_counts.get(p, 0)
                    if f >= 2:
                        heapq.heappush(heap, (-calc_score(p, f), -f , p))
                        pushed.add(p)

            if verbose and merge_count % 100 == 0:
                print(f"vocabulary size {idx}, merge {merge_count} times")

        if verbose:
            print(f"vocabulary final size {len(self.token_to_id)}, merge {merge_count} times")

        # 若关闭 byte_fallback 但未提供 unk_token，补一个
        if not self.byte_fallback and self.unk_token not in self.token_to_id:
            self.token_to_id[self.unk_token] = len(self.token_to_id)
            self.id_to_token[self.token_to_id[self.unk_token]] = self.unk_token

    # --------------------------------------------------------------------
    # 函数：编码
    # 参数：
    #     text: 输入文本
    #     add_special_tokens: 是否添加特殊 token 列表
    # 返回值：token id 列表
    # --------------------------------------------------------------------
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        if add_special_tokens and "<s>" in self.special_tokens:
            ids.append(self.special_tokens["<s>"])

        for word in self.__pre_tokenize(text):
            for tok in self.__encode_word(word):
                tid = self.token_to_id.get(tok)
                if tid is None:
                    raise KeyError(f"Token {tok!r} is not in vocabulary")
                ids.append(tid)

        if add_special_tokens and "</s>" in self.special_tokens:
            ids.append(self.special_tokens["</s>"])

        return ids

    # --------------------------------------------------------------------
    # 函数：批量编码
    # 参数：
    #     texts: 输入文本
    #     add_special_tokens: 是否添加特殊 token 列表
    # 返回值：批量 token id 列表
    # --------------------------------------------------------------------
    def encode_batch(self, texts: list[str], add_special_tokens: bool = False) -> list[list[int]]:
        return [self.encode(t, add_special_tokens) for t in texts]

    # --------------------------------------------------------------------
    # 函数：编码
    # 参数：
    #     text: 输入文本
    # 返回值：token 字符串列表
    # --------------------------------------------------------------------
    def tokenize(self, text: str) -> list[str]:
        tokens: list[str] = []
        for word in self.__pre_tokenize(text):
            tokens.extend(self.__encode_word(word))

        return tokens

    # --------------------------------------------------------------------
    # 函数：批量编码
    # 参数：
    #     texts: 输入文本
    # 返回值：批量 token 字符串列表
    # --------------------------------------------------------------------
    def tokenize_batch(self, texts: list[str]) -> list[list[str]]:
        return [self.tokenize(t) for t in texts]

    # --------------------------------------------------------------------
    # 函数：解码
    # 参数：
    #     ids: token is列表
    #     skip_special_tokens: 是否跳过特殊词元
    # 返回值：解码后字符串
    # --------------------------------------------------------------------
    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        parts: list[str] = []
        for tid in ids:
            tok = self.id_to_token.get(tid)
            if tok is None:
                continue

            if skip_special_tokens and tok in self.special_tokens:
                continue

            parts.append(tok)

        text = "".join(parts)

        # 先还原字节回退（因为 <0xNN> 是原子 token）
        if self.byte_fallback:
            text = self.__decode_byte_fallback(text)

        # 去掉 ## 前缀（子词拼接）
        text = text.replace(self._SUBWORD_PREFIX, "")

        # Ġ 还原为空格
        text = text.replace(self._PRE_SPACE_MARK, " ")

        return text

    # --------------------------------------------------------------------
    # 函数：保存分词结果
    # 参数：
    #     path: 保存路径
    # 返回值：解码后字符串
    # --------------------------------------------------------------------
    def save(self, path: str) -> None:
        data = {
            "vocab": self.token_to_id,
            "merges": [[list(k), v] for k, v in self.merges.items()],
            "token_scores": self.token_scores,
            "special_tokens": self.special_tokens,
            "byte_fallback": self.byte_fallback,
            "max_input_chars_per_word": self.max_input_chars_per_word,
            "unk_token": self.unk_token,
            "subword_prefix": self._SUBWORD_PREFIX,
        }

        with open(path, 'w', encoding=self._ENCODE_FORMAT) as f:
            json.dump(data, f, ensure_ascii = False, indent = 2)

    @classmethod
    def load(cls, path: str) -> "WordPieceTokenizer":
        with open(path, 'r', encoding = cls._ENCODE_FORMAT) as f:
            data = json.load(f)

        tok = cls(
            byte_fallback = data["byte_fallback"],
            max_input_chars_per_word=data.get("max_input_chars_per_word", 100),
            unk_token=data.get("unk_token", "[UNK]"),
        )

        tok.token_to_id = {k: int(v) for k, v in data["vocab"].items()}
        tok.id_to_token = {int(v): k for k, v in tok.token_to_id.items()}
        tok.merges = {(pair[0][0], pair[0][1]): pair[1] for pair in data["merges"]}
        tok.token_scores = data.get("token_scores", {})
        tok.special_tokens = data["special_tokens"]

        return tok

# ======================================================================
# 使用示例
# ======================================================================
corpus = (
    "low low lower lowest new newer newest "
    "the quick brown fox jumps over the lazy dog. "
    "the quick brown fox is quick. the lazy dog is lazy. "
    "playing played player plays unplayable "
    "tokenization tokenize tokenizer tokens "
    "我爱自然语言处理。自然语言处理很有趣。机器学习是人工智能的分支。 "
    "Hello world! This is a test of the WordPiece tokenizer. "
    "Unicode test: café naïve résumé 日本語 Emoji 😀🎉"
)

tokenizer = WordPieceTokenizer(byte_fallback=True)
tokenizer.train(
    corpus,
    vocab_size=500,
    special_tokens=["<pad>", "<unk>", "<s>", "</s>"],
    verbose=True,
)

print(f"\n{tokenizer}")
print(f"合并规则数: {len(tokenizer.merges)}")

# 展示学到的子词（带 ## 前缀的）
subwords = [t for t in tokenizer.token_to_id if t.startswith("##")]
print(f"子词数量（以 ## 开头）: {len(subwords)}")
print(f"部分子词示例: {subwords[:20]}")

test_texts = [
    "the quick brown fox",
    "playing unplayable player",
    "low lower lowest newest",
    "我爱自然语言处理",
    "café naïve 😀",
    "Unknown: ξψζ",
]

for text in test_texts:
    tokens = tokenizer.tokenize(text)
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)

    print(f"\n原文 : {text!r}")
    print(f"tokens: {tokens}")
    print(f"ids   : {ids}")
    print(f"解码 : {decoded!r}")
    assert decoded.strip() == text.strip(), f"往返失败: {decoded!r} != {text!r}"

# 批量接口测试
batch_ids = tokenizer.encode_batch(test_texts[:3])
batch_tokens = tokenizer.tokenize_batch(test_texts[:3])

print(f"\n批量编码首条: {batch_ids[0]}")
print(f"批量 tokenize 首条: {batch_tokens[0]}")

# 保存/加载一致性
tokenizer.save("/mnt/workspace/wordpiece_tokenizer.json")
loaded = WordPieceTokenizer.load("/mnt/workspace/wordpiece_tokenizer.json")
test = "playing unplayable 自然语言 😀"
assert loaded.encode(test) == tokenizer.encode(test)
assert loaded.tokenize(test) == tokenizer.tokenize(test)

print("\n[OK] 保存/加载一致性验证通过")
```
### 3. Unigram Language Model
Unigram 是由 Google 提出的一种子词分词算法，广泛用于 SentencePiece 工具中，被 ALBERT、T5、mBART 等模型采用。与 BPE 和 WordPiece 的**自底向上合并**思路相反，Unigram 采用**自顶向下剪枝**的策略。
#### 3.1. 核心原理
Unigram 将分词视为一个概率建模问题，假设一个句子是由若干个子词独立生成的（即一元语言模型），目标是找到使整个句子生成概率最大的子词组合方式。其训练流程如下：
1) **初始化大词表：** 从训练语料中提取所有可能的子串（如所有 n-gram），构建一个非常大的初始候选词表。
2) **估计子词概率：** 使用 EM 算法（期望最大化）估计每个子词在语料中的概率。
3) **计算删除代价：** 计算如果从词表中移除某个子词，整个语料的似然值（Loss）会增加多少。
4) **剪枝低价值子词：** 移除那些对整体似然值影响最小（即 Loss 增加最少）的一定比例（如 10%-20%）的子词。
5) **迭代优化：** 重复步骤 2 到 4，直到词表缩小到预设的目标大小。
#### 3.2. 实现细节
##### 3.2.1. 概率剪枝策略
Unigram 的核心在于其剪枝策略。在每一步迭代中：
- 算法会计算当前词表下语料的总 Loss。
- 对于词表中的每个符号，模拟将其删除，并计算新的 Loss 增量 $\Delta L$。
- 选择 $\Delta L$ 最小的前 $p \%$ 个符号进行删除（ $p$ 为超参数，通常为 10 或 20）。
  
>[!info]+ **注意：**
>基础字符（如 a-z, 0-9）通常被强制保留，以确保任何单词都能被分词，避免 OOV 问题。
##### 3.2.2. Viterbi 算法分词
在编码（推理）阶段，Unigram 不使用贪心匹配，而是使用动态规划算法（Viterbi 算法）来寻找概率最大的分词路径：
- 构建一个图，节点表示字符位置，边表示词表中存在的子词，边的权重为子词的概率。
- 使用 Viterbi 算法寻找从起点到终点的最大概率路径。

>[!example]+ **例如:**
>对于 "pug"，可能的切分有 ["p", "u", "g"]、["p", "ug"]、["pu", "g"]，算法会选择概率乘积最大的那一种。
##### 3.2.3. 子词正则化（Subword Regularization）
Unigram 的一个独特优势是支持子词正则化：
- 在训练阶段，可以根据分词概率对同一个词进行多种不同的切分采样，作为数据增强手段。
- 使得模型对分词边界不那么敏感，提高了鲁棒性，尤其在处理拼写错误或罕见词时表现更好。
##### 3.2.4. 空格处理（SentencePiece 特性）
当 Unigram 与 SentencePiece 结合使用时：
- 不再依赖空格进行预分词，而是将空格视为普通字符（通常用特殊符号 `_` 表示）纳入词表。
- 使得 Unigram 能够原生支持中文、日文等无空格语言，以及混合语言文本的处理。
#### 3.3. 代价与局限性
- **训练极其复杂且耗时：** 依赖 EM 算法和 Viterbi 搜索，训练速度和资源消耗远高于 BPE 和 WordPiece。
- **依赖初始词表质量：** 如果初始种子词表构建得不好（如遗漏了重要子串），可能会在剪枝过程中误删有效子词，影响最终效果。
- **推理速度稍慢：** 由于需要使用动态规划寻找最优路径，分词速度略慢于贪心匹配的 BPE 和 WordPiece。
- **实现门槛高：** 相比 BPE 和 WordPiece，Unigram 的数学推导和算法实现更为复杂，通常需要依赖 SentencePiece 等专业工具库。
#### 3.4. 简易代码实现
```python
import random
import re
import json
import math
from collections import Counter, defaultdict

class UnigramTokenizer:

    # 预分词：Unigram 理论上不需要预分词（空格可作为普通字符），
    # 但为了和 BPE/WordPiece 接口一致，这里按空白切分，
    # 用 \u2581 (▁) 占位符表示词首空格，避免 decode 时信息丢失。
    _RE_SPLIT: re.Pattern[str] = re.compile(r"\s+")

    # --------------------------------------------------------------------
    # 函数：初始化
    # 参数：
    #     byte_fallback: 未登录字符是否回退到字节级 <0xNN>
    #     max_token_length: 单词语长度上限
    # 返回值：None
    # --------------------------------------------------------------------
    def __init__(self, max_token_length: int = 16):
        self.max_token_length: int = max_token_length

        # token 字符串 -> 概率 概率（MLE，非 log）
        self.token_probs: dict[str, float] = {}

        # token 字符串 -> id
        self.token_to_id: dict[str, int] = {}

        # id -> token 字符串
        self.id_to_token: dict[int, str] = {}

        # 特殊 token
        self.special_tokens: dict[str, int] = {}

        # 加速 Viterbi，将词表按首字符分组
        self._trie: dict[str, dict[str, float]] = defaultdict(dict)

    # --------------------------------------------------------------------
    # 函数：词表大小
    # 参数：
    # 返回值：词表大小
    # --------------------------------------------------------------------
    def __len__(self):
        return len(self.token_to_id)

    # --------------------------------------------------------------------
    # 函数：预分词，将文本切分为"词"，并把词首空格编码为 _。
    # 参数：
    #     text: 待分词文本
    # 返回值：分词后数据
    # --------------------------------------------------------------------
    def __pre_tokenize(self, text: str) -> list[str]:
        if not text:
            return []

        # 先按空白切分，记录每段前是否有空格
        pieces = self._RE_SPLIT.split(text.strip())

        # 切分后首段无前导空格，后续段都视为带前导空格
        res: list[str] = []
        for i, p in enumerate(pieces):
            if not p:
                continue

            res.append(p if i == 0 else "_" + p)

        return res

    # --------------------------------------------------------------------
    # 函数：字符级回退函数
    # 参数：
    #     text: 输入文本数据
    # 返回值：字符回退列表
    # --------------------------------------------------------------------
    def __char_fallback(self, text: str) -> list[str]:
        return list(text)

    # --------------------------------------------------------------------
    # 函数：Viterbi 编码
    # 参数：
    #     text: 待编码文本
    # 返回值：编码后数据
    # --------------------------------------------------------------------
    def __viterbi_encode(self, text: str) -> list[str]:
        """
        Viterbi 动态规划求最大对数概率切分。
          dp[i] = 前 i 个字符的最大 log 概率
          prev[i] = 达到 dp[i] 的最优切分点
        未登录字符走单字符 fallback(若单字符也不在词表，则原样输出，保证 tokenize 永远有结果)。
        """
        n = len(text)
        if n == 0:
            return []

        NEG_INF = -float("inf")
        dp = [NEG_INF] * (n + 1)
        prev = [0] * (n + 1)
        dp[0] = 0.0

        for i in range(1, n + 1):
            # 枚举以 i 结尾的 token（起点 j）
            for j in range(max(0, i - self.max_token_length), i):
                if dp[j] == NEG_INF:
                    continue

                token = text[j:i]

                # 查找该 token 的概率
                lp = self._trie.get(token[0], {}).get(token)
                if lp is None:
                    continue

                cand = dp[j] + lp
                if cand > dp[i]:
                    dp[i] = cand
                    prev[i] = j

        # 若末尾不可达（存在未登录字符导致断链），逐字符兜底
        if dp[n] == NEG_INF:
            return self.__char_fallback(text)

        # 回溯
        tokens = []
        i = n
        while i > 0:
            j = prev[i]
            if j < 0:
                return self.__char_fallback(text)

            tokens.append(text[j:i])
            i = j

        tokens.reverse()

        return tokens

    # --------------------------------------------------------------------
    # 函数：构建 Viterbi 加速结构
    # 参数：
    # 返回值：None
    # --------------------------------------------------------------------
    def __build_trie(self):
        """按首字符分组的词表缓存，加速 Viterbi 匹配"""
        self._trie = defaultdict(dict)
        for tok, prob in self.token_probs.items():
            if prob > 0 and tok not in self.special_tokens:
                # 存储 (token, log_prob)
                self._trie[tok[0]][tok] = math.log(prob)

    # --------------------------------------------------------------------
    # 函数：按当前 vocab 重建 id 映射，保证 id 连续
    # 参数：
    # 返回值：None
    # --------------------------------------------------------------------
    def __rebuild_ids(self):
        old = self.token_to_id
        self.token_to_id = {}
        self.id_to_token = {}

        idx = 0
        # 特殊 token 优先保留原 id 区间
        for tok in self.special_tokens:
            self.token_to_id[tok] = idx
            self.id_to_token[idx] = tok
            idx += 1

        for tok in old:
            if tok in self.special_tokens:
                continue

            self.token_to_id[tok] = idx
            self.id_to_token[idx] = tok
            idx += 1

    # --------------------------------------------------------------------
    # 函数：剪枝，删除对语料似然损失最小的 token。
    # 参数：
    #     target_size: 目标大小
    #     word_freq: 词频
    # 返回值：None
    # --------------------------------------------------------------------
    def __prune(self, target_size: int, word_freq: Counter):
        """
        近似策略(SentencePiece 的 Viterbi 剪枝思想):
          对每个候选 token t, 假设移除它, 重新对语料做 Viterbi,
          若大部分词仍能用其他更短 token 切出相似概率路径，
          则删除损失小。这里用"token 概率 x 使用频次"作打分，
          损失小的先删(等价于认为其贡献最小)。
        """

        # 统计当前语料下每个 token 的实际使用频次
        self.__build_trie()
        usage: Counter = Counter()
        for word, freq in word_freq.items():
            for t in self.__viterbi_encode(word):
                usage[t] += freq

        candidates = []
        for tok, prob in self.token_probs.items():

            # 单字符不剪
            if len(tok) == 1:
                continue

            if tok in self.special_tokens:
                continue

            # 打分：使用次数 × 对数概率，越小越可删
            score = usage.get(tok, 0) * math.log(prob) if prob > 0 else -math.inf
            candidates.append((tok, score))

        # 升序：最差的先删
        candidates.sort(key = lambda x: x[1])
        num_to_remove = max(0, len(self.token_to_id) - target_size)
        removed_count = 0
        for tok, _ in candidates:
            if removed_count >= num_to_remove:
                break

            self.token_probs.pop(tok, None)
            self.token_to_id.pop(tok, None)
            removed_count += 1

        # 重建 id
        self.__rebuild_ids()

    # --------------------------------------------------------------------
    # 函数：对单个词按概率采样一条切分路径
    # 参数：
    #     text: 输入文本
    # 返回值：None
    # --------------------------------------------------------------------
    def __sample_one(self, text: str) -> list[str]:
        n = len(text)
        if n == 0:
            return []

        # 前向概率（log 空间）
        NEG_INF = -float('inf')
        alpha = [NEG_INF] * (n + 1)
        alpha[0] = 0.0

        # 记录每个 i 的所有 (j, log_prob) 前驱
        back: list[list[tuple[int, float]]] = [[] for _ in range(n + 1)]

        for i in range(1, n + 1):
            for j in range(max(0, i - self.max_token_length), i):
                if alpha[j] == NEG_INF:
                    continue

                token = text[j:i]
                lp = self._trie.get(token[0], {}).get(token)
                if lp is None:
                    continue

                cand = alpha[j] + lp
                if cand > alpha[i]:
                    alpha[i] = cand

                back[i].append((j, lp))

        if alpha[n] == NEG_INF:
            return list(text)

        # 从 n 反向采样：按 p(j) ∝ exp(alpha[j] + lp) 选前驱
        path = []
        i = n
        while i > 0:
            candidates = back[i]
            weights = [math.exp(alpha[j] + lp - alpha[i]) for j, lp in candidates]
            total = sum(weights)
            r = random.random() * total
            acc = 0.0
            chosen_j = candidates[0][0]
            for (j, _), w in zip(candidates, weights):
                acc += w
                if r <= acc:
                    chosen_j = j
                    break

            path.append(text[chosen_j:i])
            i = chosen_j

        path.reverse()

        return path

    # --------------------------------------------------------------------
    # 函数：训练 Unigram Language Model
    # 参数：
    #     corpus: 训练语料
    #     vocab_size: 目标词表大小（含特殊 token）
    #     shrinking_factor: 缩放因子
    #     num_iterations: 迭代次数
    #     special_tokens: 特殊 token 列表
    #     verbose: 是否打印进度
    # 返回值：分词后数据
    # --------------------------------------------------------------------
    def train(self, corpus: str, vocab_size: int,
              shrinking_factor: float = 0.75,
              num_iterations: int = 5,
              special_tokens: list[str] | None = None,
              verbose: bool = False) -> None:

        special_tokens = special_tokens or []
        self.special_tokens = {}
        self.token_to_id = {}
        self.id_to_token = {}
        self.token_probs = {}

        # 预分词，统计词频
        word_freq = Counter(self.__pre_tokenize(corpus))
        if not word_freq:
            raise ValueError("corpus is empty!!!")

        # 收集所有子串作为初始候选
        #    - 单字符是必需的基础单位（保证 100% 覆盖率）
        #    - 高频多字子串进入初始词表，供 EM 竞争
        substr_freq: Counter = Counter()
        chars = set()
        for w, f in word_freq.items():
            n = len(w)
            for i in range(n):
                chars.add(w[i])
                for j in range(i + 1, min(i + self.max_token_length, n) + 1):
                    substr_freq[w[i:j]] += f

        # 初始词表大小：最终 vocab_size 的数倍，留足剪枝空间
        target_init_size = max(vocab_size * 4, 1000)
        common = substr_freq.most_common(target_init_size)
        candidate_tokens = [t for t, _ in common]

        # 单字符强制加入
        for ch in chars:
            if ch not in substr_freq or substr_freq[ch] == 0:
                candidate_tokens.append(ch)

        # 去重并保存原来顺序
        seen = set()
        candidate_tokens = [t for t in candidate_tokens if not (t in seen or seen.add(t))]

        # 建立词表：特殊 token 在前，普通 token 按频次排序
        idx = 0
        for tok in special_tokens:
            self.special_tokens[tok] = idx
            self.token_to_id[tok] = idx
            self.id_to_token[idx] = tok

            # 特殊 token 概率设极小值，避免参与 Viterbi
            self.token_probs[tok] = 0.0
            idx += 1

        for tok in candidate_tokens:
            if tok not in self.token_to_id:
                self.token_to_id[tok] = idx
                self.id_to_token[idx] = tok

                # 初始概率均匀，靠 EM 迭代调整
                self.token_probs[tok] = 1.0
                idx += 1

        if verbose:
            print(f"initial vocabulary size is {len(self.token_to_id)}")

        # 迭代训练（EM + 剪枝）
        for it in range(num_iterations):
            if verbose:
                print(f"iteration {it + 1} / {num_iterations}, current vocabulary size is {len(self.token_to_id)}")

            # E 步：Viterbi 硬切分，统计 token 使用频次
            token_usage: Counter = Counter()
            for word, freq in word_freq.items():
                tokens = self.__viterbi_encode(word)

                for t in tokens:
                    token_usage[t] += freq

            total_tokens = sum(token_usage.values())
            if total_tokens == 0:
                break

            # M 步：极大似然估计 + 拉普拉斯平滑（防止 log(0)）
            for tok in self.token_probs:
                # 特殊 token 不参与概率重估
                if tok in self.special_tokens:
                    continue

                count = token_usage.get(tok, 0)

                # 加 1 平滑；分母加词表大小对应的平滑量
                self.token_probs[tok] = (count + 1) / (total_tokens + len(self.token_to_id))

            # 重新构建 trie（概率已更新）
            self.__build_trie()

            # 剪枝：目标大小按 shrinking_factor 递减
            target_size = max(vocab_size, int(len(self.token_to_id) * shrinking_factor))

            if len(self.token_to_id) > vocab_size:
                self.__prune(target_size, word_freq)

        # 最终一轮概率重估（剪枝后）
        self.__build_trie()
        token_usage = Counter()
        for word, freq in word_freq.items():
            for t in self.__viterbi_encode(word):
                token_usage[t] += freq

        total = sum(token_usage.values()) or 1
        for tok in self.token_probs:
            if tok in self.special_tokens:
                continue

            self.token_probs[tok] = (token_usage.get(tok, 0) + 1) / (total + len(self.token_to_id))

        self.__build_trie()
        self.__rebuild_ids()

        if verbose:
            print(f"final vocabulary size is {len(self.token_to_id)}")

    # --------------------------------------------------------------------
    # 函数：分词
    # 参数：
    #     text: 待分词文本
    # 返回值： token 字符串列表
    # --------------------------------------------------------------------
    def tokenize(self, text: str) -> list[str]:
        # Unigram 忽略空格，这里按空格切块后做 Viterbi
        result: list[str] = []

        for word in self.__pre_tokenize(text):
            result.extend(self.__viterbi_encode(word))

        return result

    # --------------------------------------------------------------------
    # 函数：编码
    # 参数：
    #     text: 待分词文本
    #     add_special_tokens: 添加特殊词开关
    # 返回值： token id 列表
    # --------------------------------------------------------------------
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        if add_special_tokens and '<s>' in self.special_tokens:
            ids.append(self.special_tokens['<s>'])

        for tok in self.tokenize(text):
            tid = self.token_to_id.get(tok)
            if tid is not None:
                ids.append(tid)
            else:
                # 异常处理：如果没有 fallback token
                if '<unk>' in self.special_tokens:
                    ids.append(self.special_tokens['<unk>'])

        if add_special_tokens and '</s>' in self.special_tokens:
            ids.append(self.special_tokens['</s>'])

        return ids

    # --------------------------------------------------------------------
    # 函数：解码
    # 参数：
    #     ids: token id 列表
    #     skip_special_tokens: 跳过特殊词开关
    # 返回值： 输出文本
    # --------------------------------------------------------------------
    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        parts = []
        for tid in ids:
            tok = self.id_to_token.get(tid)
            if tok is None:
                continue

            if skip_special_tokens and tok in self.special_tokens:
                continue

            parts.append(tok)

        # 直接拼接（_ 已在 tokenize 中编码为空格占位）
        return "".join(parts).replace("_", " ").strip()

    # --------------------------------------------------------------------
    # 函数：采样编码（Subword Regularization）
    # 参数：
    #     text: 输入文本
    #     n_samples: 随机采样切分方案数
    # 返回值： 输出文本
    # --------------------------------------------------------------------
    def sample_encode(self, text: str, n_samples: int = 1) -> list[list[int]]:
        """
        按语言模型概率分布随机采样切分方案。
        实现方式：对每个词计算前向概率 alpha[i]，再反向按比例随机选择前驱。
        """

        results = []
        for _ in range(n_samples):
            ids = []

            for word in self.__pre_tokenize(text):
                for tok in self.__sample_one(word):
                    tid = self.token_to_id.get(tok)
                    if tid is None:
                        if '<unk>' in self.special_tokens:
                            ids.append(self.special_tokens['<unk>'])
                    else:
                        ids.append(tid)

            results.append(ids)

        return results

    # --------------------------------------------------------------------
    # 函数：保存
    # 参数：
    #     path: 保存路径
    # 返回值：None
    # --------------------------------------------------------------------
    def save(self, path: str) -> None:
        data = {
            "token_probs": self.token_probs,
            "vocab": self.token_to_id,
            "special_tokens": self.special_tokens,
            "max_token_length": self.max_token_length,
        }

        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    # --------------------------------------------------------------------
    # 函数：加载
    # 参数：
    #     path: 文档路径
    # 返回值：None
    # --------------------------------------------------------------------
    @classmethod
    def load(cls, path: str) -> "UnigramTokenizer":
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        tok = cls(max_token_length=data.get("max_token_length", 16))
        tok.token_probs = {k: float(v) for k, v in data["token_probs"].items()}
        tok.token_to_id = {k: int(v) for k, v in data["vocab"].items()}
        tok.id_to_token = {int(v): k for k, v in tok.token_to_id.items()}
        tok.special_tokens = data["special_tokens"]
        tok.__build_trie()

        return tok

# ======================================================================
# 使用示例
# ======================================================================
corpus = (
    "low low lower lowest new newer newest "
    "the quick brown fox jumps over the lazy dog. "
    "playing played player plays unplayable "
    "我爱自然语言处理 自然语言处理很有趣 机器学习是人工智能的分支 "
    "tokenization tokenize tokenizer tokens "
    "Unicode test café naïve résumé 日本語"
)

tokenizer = UnigramTokenizer(max_token_length=8)
tokenizer.train(
    corpus,
    vocab_size=100,             # 目标词表大小
    shrinking_factor=0.8,       # 每轮保留 80% 的 token
    num_iterations=5,
    special_tokens=["<pad>", "<unk>", "<s>", "</s>"],
    verbose=True,
)

print(f"\n最终词表大小: {len(tokenizer)}")

# 测试用例
test_texts = [
    "the quick brown fox",
    "playing unplayable player",
    "我爱自然语言处理",
    "Unknown: 1234",
]

for text in test_texts:
    tokens = tokenizer.tokenize(text)
    print(f"\n原文 : {text!r}")
    print(f"tokens: {tokens}")

# 保存/加载一致性测试
tokenizer.save("/mnt/workspace/unigram_tokenizer.json")
loaded = UnigramTokenizer.load("/mnt/workspace/unigram_tokenizer.json")
test = "the quick brown fox"
assert loaded.tokenize(test) == tokenizer.tokenize(test)

print("\n[OK] 保存/加载一致性验证通过")
```
## 三. 工程化与生态整合
现代大模型分词器不再是单一算法，而是规范化 + 预分词 + 模型 + 后处理的完整流水线。
### 1. Hugging Face Tokenizers
Hugging Face Tokenizers 是目前大语言模型（LLM）生态中最流行、性能最强的分词器实现库。它为 BERT、GPT、T5 等主流预训练模型提供了强大的底层文本预处理能力。
#### 1.1. 核心流水线架构 (Pipeline Architecture)
Hugging Face Tokenizers 采用高度模块化的流水线（Pipeline）设计，将复杂的文本处理过程解耦为四个独立且可自由组合的阶段：
1) **Normalizer（标准化器）：** 负责将原始文本转换为一致的标准形式。支持 Unicode 规范化（如 NFD/NFC）、大小写转换、去除重音符号以及清理特殊字符。它可以链式组合多个操作，确保输入数据的干净与统一。
2) **PreTokenizer（预分词器）：** 在核心算法执行前，将标准化后的文本进行初步拆分，为后续的子词合并提供基础边界。常见的策略包括基于空格分割（Whitespace）、基于正则表达式分割（如 GPT 系列使用的复杂正则）以及字节级预处理（ByteLevel）。
3) **Model（核心分词模型）：** 这是流水线的核心引擎，负责执行实际的子词切分算法并将文本映射为 ID。它全面支持三种主流算法：BPE（字节对编码）、WordPiece（基于概率的合并）和 Unigram Language Model（基于概率选择最优子词集合）。
4) **PostProcessor（后处理器）：** 负责应用最终的转换，主要是针对特定模型任务添加特殊标记（Special Tokens），例如为 BERT 添加 `[CLS]` 和 `[SEP]`，或为 GPT 添加 `<|endoftext|>`，同时处理序列的截断（Truncation）与填充（Padding）。
#### 1.2. 核心工程特点
Hugging Face Tokenizers 之所以能成为工业界和开源社区（如 Qwen、DeepSeek、GLM 等模型）的首选基础设施，主要得益于以下工程优势：
##### 1.2.1. 基于 Rust 的极致性能
Tokenizers 的核心引擎完全由 Rust 语言编写，相比纯 Python 实现，其批量处理速度通常快 10 到 100 倍。在服务器 CPU 上处理 1GB 文本仅需不到 20 秒，彻底解决了大规模语料预处理和实时推理时的性能瓶颈。
##### 1.2.2. 对齐追踪与偏移映射 (Offset Mapping)
这是其区别于许多传统分词器的重要特性。在处理过程中，Tokenizers 能够始终保留原始文本的字符位置映射。这意味着你可以精准地知道某个 Token ID 对应原始字符串中的哪几个字符，这对于信息抽取、命名实体识别（NER）等需要字符级对齐的任务至关重要。
##### 1.2.3. 字节级 BPE (BBPE) 与零 OOV
通过引入字节级预处理（ByteLevel），Tokenizers 将文本先转换为 UTF-8 字节流。这种设计从根本上解决了 OOV（未登录词）问题，因为任何罕见的 Unicode 字符、表情符号或特殊符号都可以被无损地映射为字节序列。这对于代码生成和多语言模型尤为关键。
##### 1.2.4. 高度模块化与生产就绪
流水线的四个阶段完全解耦，开发者可以根据需求自由替换任何一个组件（例如自定义 Normalizer 或 PreTokenizer）。同时，它原生支持异步编码（async_encode）、高效的内存管理策略以及多线程批量处理，专为高并发的生产环境设计。
##### 1.2.5. 与 Transformers 生态无缝集成
在 Hugging Face 的 transformers 库中，Tokenizers 作为“快速后端（Fast Tokenizers）”被深度集成。它不仅支持所有主流预训练模型的加载，还能自动处理不同模型架构所需的特殊输入格式（如自动生成 attention_mask 和 token_type_ids），提供开箱即用的体验。
#### 1.3. 使用示例
```python
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers, decoders
from tokenizers.processors import TemplateProcessing

# ==========================================
# 准备训练语料
# ==========================================

corpus_file = "/mnt/workspace/tokenizers_corpus.txt"

with open(corpus_file, "w", encoding = "utf-8") as f:
    f.write("Hugging Face Tokenizers requires a decoder to reverse pre-tokenization. \n")
    f.write("大语言模型微调时，流水线设计让自定义分词器变得非常灵活。\n")
    f.write("Unicode test: café naïve résumé 日本語 Emoji 😀🎉 \n")

# ==========================================
# 构建并训练 Tokenizer 流水线
# ==========================================

# 构建 Byte-level BPE 分词器
tokenizer = Tokenizer(models.BPE())

# 配置预分词器
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.normalizer = normalizers.NFKC()

# 配置解码器
tokenizer.decoder = decoders.ByteLevel()

# 配置训练器
special_tokens: list[str] = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
trainer = trainers.BpeTrainer(
    vocab_size = 30000,
    special_tokens = special_tokens,
    initial_alphabet = pre_tokenizers.ByteLevel.alphabet()
)

print("🚀 开始训练 Tokenizer...")
tokenizer.train(files=[corpus_file], trainer = trainer)

# 配置后处理器
tokenizer.post_processor = TemplateProcessing(
    single = "[CLS] $A [SEP]",
    special_tokens = [("[CLS]", 2), ("[SEP]", 3)],
)

print("✅ 训练完成！")

# ==========================================
# 编码与解码测试
# ==========================================
test_text: str = "Tokenizers 极速分词测试！"
print(f"\n📝 原始文本: {test_text}")

# 编码文本
encoding = tokenizer.encode(test_text)
print(f"🔪 切分结果 (Tokens): {encoding.tokens}")
print(f"🔢 词汇 ID (Ids): {encoding.ids}")
print(f"📍 字符偏移量 (Offsets): {encoding.offsets}")

# 解码还原
decoded_text: str = tokenizer.decode(encoding.ids, skip_special_tokens = True)
print(f"🔄 解码还原: {decoded_text}")

# ==========================================
# 保存模型并清理
# ==========================================
model_path: str = "/mnt/workspace/test_hf_tokenizer.json"
tokenizer.save(model_path)

print(f"\n💾 模型已保存至: {model_path}")
```
### 2. SentencePiece
SentencePiece 是由 Google 开发的一款开源、无监督的文本分词器（Tokenizer）和去分词器（Detokenizer），专为基于神经网络的文本生成系统设计。它的核心设计理念是将文本视为纯粹的 Unicode 字符序列，直接从原始句子中学习子词（Subword）分割规则，从而彻底摆脱了对特定语言预处理（如英文的 Moses 分词、中日文的 MeCab 分词）的依赖。
#### 2.1. 核心架构与工作原理
SentencePiece 的系统架构主要由四个核心模块组成，形成了一个完整的端到端处理流水线：
1) **规范化器（Normalizer）：** 负责将语义等价的 Unicode 字符转换为标准形式（如基于 NFKC 的文本规范化），统一全角/半角、大小写等，确保输入数据的干净与一致。
2) **训练器（Trainer）：** 从规范化后的原始语料中训练子词分割模型。用户可指定词汇表大小（vocab_size）和算法类型（如 BPE 或 Unigram）。
3) **编码器（Encoder）：** 将输入文本规范化，利用训练好的模型将其切分为子词序列，并可直接映射为神经网络所需的词汇 ID 序列。
4) **解码器（Decoder）：** 执行逆向操作，将子词序列或 ID 序列无损地还原为原始文本。
#### 2.2. 核心工程特点
##### 2.2.1. 语言无关性与纯数据驱动（Language Independent & Purely Data Driven）
SentencePiece 将所有文本视为 Unicode 字符序列，不依赖任何语言特定的逻辑或手工规则。它可以直接从原始句子（Raw Sentences）中进行训练，无需预先分词。这极大简化了多语言模型（尤其是包含中、日、韩等无空格分隔语言）的预训练流水线，降低了系统复杂度。
##### 2.2.2. 无损可逆的分词机制（Lossless Tokenization）
传统分词方法在处理空格时容易丢失信息。SentencePiece 巧妙地将空格视为基本符号，使用特殊的元符号 _（U+2581）来转义空格。这使得分词（Encoding）与去分词（Decoding）成为严格可逆的操作，解码结果能精确还原原始的空格、换行等空白字符布局。
##### 2.2.3. 直接生成词汇 ID（Direct Vocabulary ID Generation）
SentencePiece 内部直接管理“词汇到 ID”的映射关系。它不仅能输出子词片段，还能直接从原始句子生成神经网络所需的 ID 序列（如 `<unk>`, `<s>`, `</s>`, `<pad>` 等控制符号均可自定义配置）。这避免了在模型训练和推理阶段进行额外的字典转换，提升了工程效率。
##### 2.2.4. 支持多种先进的子词算法
SentencePiece 高度工程化地封装了两种主流且互补的无监督子词建模算法：
- **BPE（Byte-Pair Encoding）：** 以贪心迭代方式合并高频相邻符号对，收敛快、压缩率高。
- **Unigram Language Model：** 基于概率准则，通过 EM 算法优化子词集及其先验概率分布，具备更优的切分多样性控制能力与泛化性，尤其擅长处理未登录词（OOV）。
##### 2.2.5. 子词正则化与 BPE-dropout
为了增强神经翻译模型的鲁棒性和准确率，SentencePiece 支持子词正则化（Subword Regularization）和 BPE-dropout。通过在每次参数更新时采样不同的分割方式，可以有效防止模型对特定分词结果的过拟合。
##### 2.2.6. 极致的性能与轻量化部署
- **高吞吐：** 分割速度极快（约 50,000 句/秒），在处理非空格分隔语言（如日文）时，速度远超传统的 subword-nmt 工具。
- **低内存：** 加载模型后的内存占用仅约 6MB。
- **自包含（Self-contained）：** 采用高效的 Protocol Buffer 二进制格式存储模型，只要使用相同的模型文件，就能保证分词/去分词结果的绝对一致性与可复现性，非常便于模型的跨平台分发与部署。
#### 2.3. 典型应用场景
- **多语言大模型预训练：** 如 T5、mBART、ALBERT 等，利用其语言无关性统一处理数十种语言的语料。
- **CJK（中日韩）语言处理：** 无需依赖 Jieba、MeCab 等外部分词工具，直接处理连续文本。
- **资源受限的推理部署：** 凭借其轻量级和高性能，非常适合在边缘设备或高并发在线翻译服务中作为实时预处理组件。
#### 2.4. 使用示例
```python
import sentencepiece as spm

# ==========================================
# 准备训练语料
# ==========================================
corpus_file = "/mnt/workspace/sentence_piece_corpus.txt"
with open(corpus_file, "w", encoding = "utf-8") as f:
    f.write("SentencePiece is an unsupervised text tokenizer and detokenizer.\n")
    f.write("它专为基于神经网络的文本生成系统设计，无需预先分词。\n")
    f.write("大语言模型微调时，构建自定义词表非常关键。\n")
    f.write("Unicode test: café naïve résumé 日本語 Emoji 😀🎉 \n")

# ==========================================
# 训练 SentencePiece 模型
# ==========================================
model_prefix = "/mnt/workspace/test_sp_model"

spm.SentencePieceTrainer.train(
    input = corpus_file,
    model_prefix = model_prefix,        # 模型输出前缀，会生成 .model 和 .vocab 文件
    vocab_size = 300,                   # 词表大小（示例中设小一点，实际大模型通常在32000以上）
    model_type = "bpe",                 # 算法类型：'bpe' 或 'unigram'
    character_coverage = 1.0,           # 字符覆盖率，中文建议设为 1.0 防止生僻字被忽略
    normalization_rule_name = "nfkc",   # 使用 NFKC 规范化，统一全角半角
    bos_id = 0, eos_id = 1,             # 定义开始和结束符的 ID
    pad_id = 2, unk_id = 3,             # 定义填充和未知符的 ID
)
print("✅ 训练完成！")

# ==========================================
# 加载模型并进行编码/解码测试
# ==========================================
sp = spm.SentencePieceProcessor(model_file = model_prefix + ".model")

test_text = "SentencePiece 非常适合魔塔平台的模型微调任务。"
print(f"\n📝 原始文本: {test_text}")

# 文本 -> 子词片段 (Pieces)
pieces = sp.encode(test_text, out_type=str)
print(f"🔪 切分结果 (Pieces): {pieces}")

# 文本 -> 词汇 ID (Ids) - 这是喂给神经网络的格式
ids = sp.encode(test_text, out_type=int)
print(f"🔢 词汇 ID (Ids): {ids}")

# 解码：IDs -> 文本 (验证无损还原)
decoded_text = sp.decode(ids)
print(f"🔄 解码还原: {decoded_text}")

# 获取词表信息
print(f"\n📊 词表大小: {sp.get_piece_size()}")
print(f"🔍 ID 为 3 的符号是: '{sp.id_to_piece(3)}'")
```