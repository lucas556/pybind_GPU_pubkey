# CUDA 全 GPU BIP39 前缀筛选

输入外部 2048 词表和 11 词前缀，在 GPU 内完成：

1. 生成第 12 个助记词；
2. 验证完整 12 词 BIP39 checksum；
3. PBKDF2-HMAC-SHA512（2048 轮，统一通用路径，支持 HMAC key ≤128 / >128 字节）；
4. BIP32 CKDpriv；
5. secp256k1 固定基点 Comb W=9 公钥乘法；
6. 与同一路径下的一个或多个目标压缩公钥比较并输出命中助记词。

不执行唯一词过滤，不保存 checkpoint/完成记录，仅支持单 GPU。

## 文件

| 文件 | 作用 |
|---|---|
| `ecc.cuh` | 16×16-bit 域算术、专用平方、加法链求逆、Jacobian 点操作、Comb W=9 标量乘法 |
| `comb_table.cuh` | 自动生成的 `G_COMB[512]` 固定基点 Comb 表 |
| `pbkdf2.cuh` | GPU SHA-512 / HMAC / PBKDF2 `kdf::derive()` |
| `sha256.cuh` | GPU 16 字节 entropy SHA-256，返回 BIP39 checksum 高 4 bit |
| `bip32.cuh` | HMAC、BIP32 root、`from_root()` 路径派生 |
| `prefix_filter.cuh` | 三个 GPU kernel：生成/校验、PBKDF2、路径派生/匹配 |
| `prefix_filter.cu` | `_cuda_prefix` pybind11 扩展、词表/显存 workspace、kernel 调度 |
| `prefix_pubkeys.py` | Python API：`Wordlist`、`PrefixMatcher`、`Match`、`match_prefixes`、`match_prefix_file` |
| `test_prefix_filter.py` | GPU/API 端到端测试 |
| `test_bip32_cpu.py` | CPU 编译同一算术并用 UBSan 对拍 ECC/派生 |
| `test_kdf_cpu.py` | CPU PBKDF2 对拍，含 key ≤128 / >128 边界 |
| `CMakeLists.txt` | 构建 `_cuda_prefix` |

## 编译

手动编译（示例 `sm_86`）：

```bash
EXT=$(python3-config --extension-suffix)
INC=$(python3 -m pybind11 --includes)
nvcc -O3 -std=c++17 -arch=sm_86 -shared -Xcompiler -fPIC $INC \
  prefix_filter.cu -o "_cuda_prefix$EXT"
```

或 CMake：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DPython_EXECUTABLE="$(command -v python)" \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build --parallel
PYTHONPATH="$PWD/build${PYTHONPATH:+:$PYTHONPATH}" python -m unittest -v test_prefix_filter
```

依赖：`pybind11`、`mnemonic`；测试需要 `cryptography`。

## 使用

### 外部词表

`Wordlist` 要求恰好 2048 个不重复、非空、无空白词；主机侧 NFKD 归一化，每个词最多 128 UTF-8 字节。

```python
from mnemonic import Mnemonic
from prefix_pubkeys import Wordlist

wordlist = Wordlist.from_file("wordlist.txt")
# 或 wordlist = Wordlist.from_words(Mnemonic("english").wordlist)
```

### 批量前缀

```python
from prefix_pubkeys import PrefixMatcher

matcher = PrefixMatcher(
    wordlist,
    master_threads=128,   # 32/64/96/128
    ckd_threads=128,      # 32/64/96/128
    max_prefixes=2048,    # 每个前缀 128 候选，默认 262144 候选/批
)

hits = matcher.match_batch(
    ["abandon " * 11, "ability " * 11],
    target_hex,           # 单个目标，或目标列表（33 字节 02/03 / 65 字节 04）
    path="m/44'/0'/0'/0/0",
    passphrase="",
)
# Match(prefix_index, x, last_word_index, mnemonic,
#       line_number=None, target_index=None)
# matcher.last_stats -> prefix_count, candidate_count, target_count,
#                       invalid_checksum, match_count
```

`PrefixMatcher` 构造时分配约 45–50MB 显存并上传词表（约 90–100 ms），批量/循环调用时应复用同一对象。`master_threads`/`ckd_threads` 只接受 `32, 64, 96, 128`。

多个目标共用同一个 `path` 和 `passphrase` 时直接传列表：

```python
hits = matcher.match_batch(
    prefixes,
    [pubkey1_hex, pubkey2_bytes, pubkey3_hex],
    path="m/44'/0'/0'/0/0",
    passphrase="",
)
for hit in hits:
    print(hit.target_index, hit.mnemonic)
```

每个候选只派生一次公钥，然后按输入顺序与所有目标比较。`Match.target_index`
是第一个匹配目标在输入列表中的下标；单个目标仍可沿用旧调用方式，此时下标为
0。列表不能为空，每个元素都可以是 33 字节压缩或 65 字节未压缩 SEC1 公钥
（`bytes`、十六进制字符串或带 `Recovered Public Key (hex):` 前缀的字符串）。
不同目标若对应不同派生路径，不适用于这个接口。

### 便捷接口

```python
from prefix_pubkeys import match_prefixes

hits = match_prefixes(prefixes, target_hex, wordlist=wordlist,
                      path="m/44'/0'/0'/0/0", passphrase="")
# 也可以传 matcher=已复用的 PrefixMatcher，避免重复初始化
```

### 文件流式接口

```python
from prefix_pubkeys import match_prefix_file

hits = match_prefix_file(
    "prefixes.txt", target_hex, wordlist=wordlist,
    chunk_prefixes=2048,
    path="m/44'/0'/0'/0/0", passphrase="",
    output_path="matches.tsv",
)
```

语义：

- 每个非空行是一个 11 词前缀；空行跳过；
- `prefix_index` 是非空前缀的 0-based 序号；
- `Match.line_number` 是原始文件 1-based 物理行号；
- 解析错误包含物理行号；
- `output_path` 以 **追加模式** 打开，命中写入：
  ```
  line_number  prefix_index  target_index  x  last_word_index  mnemonic
  ```
  （制表符分隔）；
- 不做 checkpoint、完成记录或去重；重复运行同一文件会重复处理/追加输出；
- 没有 `hit_capacity` 截断：`match_hits` 每候选写 1 字节命中标志，主机按输入顺序扫描，返回全部命中；
- 单次批量 `max_prefixes` 可通过 `PrefixMatcher`/`chunk_prefixes` 调整。

## 核心设计

### GPU kernels

- `generate_validate_build`：1 block / 前缀，128 线程；共享前缀字符串，计算 121-bit entropy 前缀 + x(7bit)，SHA-256 得 checksum，生成完整 12 词并验证完整 checksum；资源约 39 regs、0 stack。
- `masters_packed`：1 线程 / 候选，统一 `kdf::derive()`（PBKDF2-HMAC-SHA512 2048 轮）+ BIP32 root；`__launch_bounds__(128,3)`。
- `match_hits`：1 线程 / 候选，`from_root()` CKDpriv + Comb W=9 公钥只派生一次，再顺序比较同一路径下的所有目标，写 1 byte hit flag，仅在命中时写目标下标；`__launch_bounds__(128,3)`。额外比较开销为每候选 O(目标数 × 33 字节)，不会按目标数重复 PBKDF2/BIP32/ECC。

### 显存布局

- 词表：`word_offsets[2049] uint32 + word_lengths[2048] uint16 + word_bytes[]`，上传一次复用；
- 前缀：`P*11 uint16`；候选 blob：`P*128 * stride`，`stride = 12*max_word_bytes + 11`；
- 候选长度、末词索引、master（64B/候选）、hit flags（1B/候选）、命中目标下标（4B/候选，仅命中时写入）；
- 目标公钥：`target_count * 33` 字节，按列表顺序连续存放，每个批次上传一次；
- 默认英文词表 `max_word_bytes=8`、`stride=107`，262144 候选时 candidate blob ≈ 28MB、master ≈ 16MB。

### ECC

- 16 个 16-bit limb，展开 schoolbook 乘法；
- 对称专用平方；
- 255 平方 + 15 乘法的固定指数加法链求逆；
- Jacobian 点倍/混合加法；
- 固定基点 `G` 使用 9-bit Lim-Lee Comb：`D=29`，约 28 次点倍 + 29 次混合加法。

### 安全性说明

- ECC 为 variable-time 实现，不适合作为钱包私钥侧信道防护；
- 候选/命中字符串会经过主机内存；设备 workspace 在释放时尽力清零；
- 不要将真实助记词或私钥写入日志、命令行或代码。

## 验证

```bash
python test_kdf_cpu.py
python test_bip32_cpu.py
python -m unittest -v test_prefix_filter
```

当前验证：

- `test_kdf_cpu.py`：51 PBKDF2 用例；
- `test_bip32_cpu.py`：287 ECC/标量/派生用例；
- `test_prefix_filter.py`：8 个 GPU/API 测试（外部词表、Unicode/NFKD、重复词、两种 SEC1 目标、文件流式、全命中顺序、同路径多目标与目标下标、错误行号等）。
