# search_multi.py
#!/usr/bin/env python3
import hashlib
import json
import logging
import math
import os
import sys
import time

from prefix_pubkeys import Wordlist, PrefixMatcher

# ============================================================
# 配置区
# ============================================================

# 固定词，数量可以是 1..11
# 例如：
#   9 个固定词 -> 自动遍历第 10、11 位
#   8 个固定词 -> 自动遍历第 9、10、11 位
BASE_WORDS = "abandon abandon abandon abandon abandon abandon abandon abandon".split()

# 目标公钥列表，列表顺序就是输出中的 target_index（从 0 开始）。
# 支持 33 字节压缩公钥或 65 字节非压缩公钥，元素可以是 bytes 或 hex 字符串。
# 这些目标必须在同一个 PATH、同一个 PASSPHRASE 下派生。
TARGETS = [
    "04c......",  # TUxxxxxx
    "04......"

# 为兼容误写成单个字符串的情况，自动包装成列表。
if isinstance(TARGETS, (str, bytes, bytearray, memoryview)):
    TARGETS = [TARGETS]
else:
    try:
        TARGETS = list(TARGETS)
    except TypeError:
        raise SystemExit("TARGETS 必须是公钥，或公钥列表/元组等可迭代对象")

if not TARGETS:
    raise SystemExit("TARGETS 至少需要一个目标公钥")

PATH = "m/44'/195'/0'/0/0"
PASSPHRASE = ""

WORDLIST_FILE = "wordlist.txt"

# 命中结果追加写入的 TSV 文件；空字符串表示不写
HITS_FILE = "hits.csv"

# 日志文件；空字符串表示只输出到 stdout
LOG_FILE = "search.log"

# checkpoint 文件；空字符串表示禁用断点续跑
CHECKPOINT_FILE = "search.checkpoint.json"

# 进度日志间隔，单位秒
PROGRESS_INTERVAL = 30.0

# True：任意目标首次命中后停止并保留 checkpoint（原脚本行为）。
# False：继续搜完所有前缀，把全部命中追加到 HITS_FILE，完成后删除 checkpoint。
STOP_ON_FIRST_HIT = True

# ============================================================
# 搜索词排除规则
# ============================================================

# 全局规则：作用于所有可变搜索位置
# 所有搜索位置都不出现这些具体词
GLOBAL_EXCLUDE_WORDS = {
}

# 所有搜索位置都不出现这些前缀开头的词
GLOBAL_EXCLUDE_PREFIXES = (
)

# 按位置排除具体词，key 是助记词位置（从 1 开始）
# 例如：第 11 位不出现 "about"
POS_EXCLUDE_WORDS = {
    # 11: {"about"},
}

# 按位置排除前缀开头的词
# 例如：第 11 位不出现 f 开头的词
POS_EXCLUDE_PREFIXES = {
    # 9: ("c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z"),
}
# "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z"

# 按位置只搜索指定词
# 例如：第 11 位只搜索这些词
POS_ONLY = {
    # 11: ["abandon", "able" ],
}


# ============================================================
# 日志配置
# ============================================================

def setup_logging():
    handlers = [logging.StreamHandler(sys.stdout)]
    if LOG_FILE:
        handlers.append(logging.FileHandler(LOG_FILE, "a", encoding="utf-8"))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )
    return logging.getLogger("search9")


logger = setup_logging()


# ============================================================
# 加载词表并动态计算搜索位置
# ============================================================

wordlist = Wordlist.from_file(WORDLIST_FILE)

K = len(BASE_WORDS)
if K > 11:
    raise SystemExit(f"BASE_WORDS 最多只能是 11 个词，当前为 {K}")

# 固定词必须存在于 2048 词表中
for word in BASE_WORDS:
    try:
        wordlist.index(word)
    except KeyError:
        raise SystemExit(f"固定词不在词表中: {word!r}")

base_text = " ".join(BASE_WORDS)

W = len(wordlist.words)
assert W == 2048

# 需要搜索的助记词位置
# K=9 -> [10, 11]
# K=8 -> [9, 10, 11]
# K=11 -> []
VARIABLE_POSITIONS = list(range(K + 1, 12))
valid_positions = set(VARIABLE_POSITIONS)

# 校验所有按位置配置的 key
for name, mapping in (
    ("POS_EXCLUDE_WORDS", POS_EXCLUDE_WORDS),
    ("POS_EXCLUDE_PREFIXES", POS_EXCLUDE_PREFIXES),
    ("POS_ONLY", POS_ONLY),
):
    for pos in mapping:
        if pos not in valid_positions:
            raise SystemExit(
                f"{name} 中的位置 {pos} 不合法；"
                f"当前可配置位置为 {VARIABLE_POSITIONS}"
            )

# 构建每个可变位置的候选词集合
POS_WORDS = []
POS_SIZES = []

for pos in VARIABLE_POSITIONS:
    excluded_words = (
        set(GLOBAL_EXCLUDE_WORDS)
        | set(POS_EXCLUDE_WORDS.get(pos, ()))
    )

    excluded_prefixes = tuple(GLOBAL_EXCLUDE_PREFIXES) + tuple(
        POS_EXCLUDE_PREFIXES.get(pos, ())
    )

    if pos in POS_ONLY:
        base_words = list(POS_ONLY[pos])
        for word in base_words:
            try:
                wordlist.index(word)
            except KeyError:
                raise SystemExit(
                    f"POS_ONLY[{pos}] 中的词不在词表中: {word!r}"
                )
    else:
        base_words = list(wordlist.words)

    words = []
    for word in base_words:
        if word in excluded_words:
            continue
        if excluded_prefixes and word.startswith(excluded_prefixes):
            continue
        words.append(word)

    if not words:
        raise SystemExit(
            f"第 {pos} 位候选词集合为空，"
            "请检查 POS_ONLY / 排除词 / 排除前缀配置"
        )

    POS_WORDS.append(words)
    POS_SIZES.append(len(words))

N_VAR = len(POS_WORDS)

TOTAL_PREFIXES = 1
for n in POS_SIZES:
    TOTAL_PREFIXES *= n

TOTAL_CANDIDATES = TOTAL_PREFIXES * 128


# ============================================================
# 全局前缀索引解码
# ============================================================

def decode_coords(index):
    """把全局 prefix_index 解码为每个可变位置的候选序号。"""
    coords = [0] * N_VAR
    rem = index
    for j in range(N_VAR - 1, -1, -1):
        rem, coords[j] = divmod(rem, POS_SIZES[j])
    return coords


def make_prefix_from_index(index):
    if N_VAR == 0:
        return base_text

    coords = decode_coords(index)
    variable_words = [POS_WORDS[j][coords[j]] for j in range(N_VAR)]

    if base_text:
        return base_text + " " + " ".join(variable_words)
    return " ".join(variable_words)


def iter_prefixes(start_index):
    for index in range(start_index, TOTAL_PREFIXES):
        yield index, make_prefix_from_index(index)


# ============================================================
# checkpoint
# ============================================================

def target_for_signature(target):
    """把 TARGETS 元素规范成 JSON 可序列化文本，保持列表顺序。"""
    if isinstance(target, (bytes, bytearray, memoryview)):
        return "bytes:" + bytes(target).hex()
    return "text:" + str(target).strip()


def target_for_log(target):
    if isinstance(target, (bytes, bytearray, memoryview)):
        return bytes(target).hex()
    return str(target).strip()


def build_signature():
    payload = {
        "base_words": BASE_WORDS,
        "variable_positions": VARIABLE_POSITIONS,
        "pos_words": POS_WORDS,
        # 列表顺序决定 hit.target_index，所以签名必须保留顺序。
        "targets": [target_for_signature(t) for t in TARGETS],
        "path": PATH,
        "passphrase": PASSPHRASE,
    }
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


SIGNATURE = build_signature()


def load_checkpoint():
    if not CHECKPOINT_FILE or not os.path.exists(CHECKPOINT_FILE):
        return 0, False

    try:
        with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
            state = json.load(f)
    except Exception as exc:
        raise SystemExit(
            f"checkpoint 文件损坏或无法读取: {CHECKPOINT_FILE}: {exc}\n"
            "确认后可以删除该文件重新开始"
        )

    if state.get("signature") != SIGNATURE:
        raise SystemExit(
            "checkpoint 与当前搜索配置不一致"
            "（固定词/候选集合/目标公钥列表/路径/passphrase 发生了变化）\n"
            f"请确认后删除 {CHECKPOINT_FILE} 重新开始"
        )

    processed = int(state.get("processed", 0))
    found_hit = bool(state.get("found_hit", False))

    if processed < 0 or processed > TOTAL_PREFIXES:
        raise SystemExit(
            f"checkpoint processed 值非法: {processed} / {TOTAL_PREFIXES}"
        )

    return processed, found_hit


def save_checkpoint(processed, found_hit=False):
    if not CHECKPOINT_FILE:
        return

    state = {
        "signature": SIGNATURE,
        "processed": int(processed),
        "total_prefixes": int(TOTAL_PREFIXES),
        "found_hit": bool(found_hit),
    }
    tmp = CHECKPOINT_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, CHECKPOINT_FILE)


def remove_checkpoint():
    if CHECKPOINT_FILE and os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)


# ============================================================
# GPU matcher
# ============================================================

matcher = PrefixMatcher(
    wordlist,
    master_threads=128,
    ckd_threads=128,
    max_prefixes=2048,
)


# ============================================================
# 进度日志
# ============================================================

last_report_elapsed = 0.0
RESUME_FROM = 0


def fmt_duration(seconds):
    if seconds is None or not math.isfinite(seconds):
        return "--:--:--"
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def report_progress(processed, start_time, force=False):
    global last_report_elapsed

    now = time.monotonic()
    elapsed = now - start_time

    if not force and elapsed - last_report_elapsed < PROGRESS_INTERVAL:
        return
    last_report_elapsed = elapsed

    done_this_run = processed - RESUME_FROM
    speed = done_this_run / elapsed if elapsed > 0 else 0.0
    cand_speed = speed * 128.0
    pct = processed * 100.0 / TOTAL_PREFIXES if TOTAL_PREFIXES else 100.0
    eta = (TOTAL_PREFIXES - processed) / speed if speed > 0 else float("inf")

    logger.info(
        "progress %s/%s (%.2f%%) | elapsed %s | "
        "speed %.1f prefixes/s = %.2f M cand/s | ETA %s",
        f"{processed:,}",
        f"{TOTAL_PREFIXES:,}",
        pct,
        fmt_duration(elapsed),
        speed,
        cand_speed / 1e6,
        fmt_duration(eta),
    )


# ============================================================
# 批次处理
# ============================================================

out = None


def process_batch(batch, base):
    hits = matcher.match_batch(
        batch,
        TARGETS,
        path=PATH,
        passphrase=PASSPHRASE,
    )

    for hit in hits:
        if not 0 <= hit.target_index < len(TARGETS):
            raise RuntimeError(
                f"matcher 返回了非法 target_index={hit.target_index}"
            )

        global_prefix = base + hit.prefix_index

        coords = decode_coords(global_prefix)
        var_words = [POS_WORDS[j][coords[j]] for j in range(N_VAR)]
        var_indices = [wordlist.index(w) for w in var_words]

        pos_text = " ".join(
            f"pos{VARIABLE_POSITIONS[j]}={var_words[j]}(idx={var_indices[j]})"
            for j in range(N_VAR)
        )

        logger.info(
            "HIT target_index=%d target=%s prefix_index=%d %s "
            "x=%d last_word_index=%d mnemonic=%s",
            hit.target_index,
            target_for_log(TARGETS[hit.target_index]),
            global_prefix,
            pos_text,
            hit.x,
            hit.last_word_index,
            hit.mnemonic,
        )

        if out is not None:
            fields = [str(global_prefix)]
            for j in range(N_VAR):
                fields.extend([
                    str(VARIABLE_POSITIONS[j]),
                    str(var_indices[j]),
                    var_words[j],
                ])
            # 原字段顺序保持不变，在最后追加 target_index。
            fields.extend([
                str(hit.x),
                str(hit.last_word_index),
                hit.mnemonic,
                str(hit.target_index),
            ])
            out.write("\t".join(fields) + "\n")
            out.flush()

    return len(hits), int(matcher.last_stats["invalid_checksum"])


# ============================================================
# 主搜索
# ============================================================

def main():
    global RESUME_FROM, out

    resume_from, prior_found = load_checkpoint()

    # STOP_ON_FIRST_HIT=False 时，即使 checkpoint 中记录过 found_hit，
    # 也不应阻止续跑继续搜索其他命中。
    if prior_found and STOP_ON_FIRST_HIT:
        logger.info(
            "checkpoint 显示上一次运行已经命中；如需重新搜索，请删除 %s",
            CHECKPOINT_FILE,
        )
        return

    if resume_from >= TOTAL_PREFIXES:
        logger.info(
            "checkpoint 显示所有前缀已经处理完成；"
            "删除 checkpoint 后重新运行可重新搜索"
        )
        remove_checkpoint()
        return

    RESUME_FROM = resume_from

    if HITS_FILE:
        out = open(HITS_FILE, "a", encoding="utf-8")

    start_time = time.monotonic()
    processed = resume_from

    total_matches = 0
    total_invalid = 0
    found_hit = False
    stopped_after_hit = False

    batch = []

    logger.info(
        "start wordlist=%d fixed_words=%d variable_positions=%s "
        "pos_sizes=%s target_count=%d total_prefixes=%d "
        "total_candidates=%d batch_prefixes=%d batch_candidates=%d "
        "resume_from=%d stop_on_first_hit=%s",
        W,
        K,
        VARIABLE_POSITIONS,
        POS_SIZES,
        len(TARGETS),
        TOTAL_PREFIXES,
        TOTAL_CANDIDATES,
        matcher.max_prefixes,
        matcher.max_prefixes * 128,
        resume_from,
        STOP_ON_FIRST_HIT,
    )

    if resume_from > 0:
        logger.info(
            "resuming from %s/%s (%.2f%%)",
            f"{resume_from:,}",
            f"{TOTAL_PREFIXES:,}",
            resume_from * 100.0 / TOTAL_PREFIXES,
        )

    report_progress(processed, start_time, force=True)

    try:
        for _global_index, prefix in iter_prefixes(resume_from):
            batch.append(prefix)

            if len(batch) < matcher.max_prefixes:
                continue

            n_hits, n_invalid = process_batch(batch, processed)
            total_matches += n_hits
            total_invalid += n_invalid
            processed += len(batch)
            batch.clear()

            if n_hits:
                found_hit = True
                if STOP_ON_FIRST_HIT:
                    stopped_after_hit = True
                    save_checkpoint(processed, True)
                    logger.info("HIT found, stopping search.")
                    break

            save_checkpoint(processed, False)
            report_progress(processed, start_time)

        if not stopped_after_hit and batch:
            n_hits, n_invalid = process_batch(batch, processed)
            total_matches += n_hits
            total_invalid += n_invalid
            processed += len(batch)
            batch.clear()

            if n_hits:
                found_hit = True
                if STOP_ON_FIRST_HIT:
                    stopped_after_hit = True
                    save_checkpoint(processed, True)
                    logger.info("HIT found, stopping search.")

            if not stopped_after_hit:
                save_checkpoint(processed, False)

        if not stopped_after_hit and processed == TOTAL_PREFIXES:
            remove_checkpoint()

        if not stopped_after_hit:
            report_progress(processed, start_time, force=True)

        elapsed = time.monotonic() - start_time
        done_this_run = processed - RESUME_FROM
        speed = done_this_run / elapsed if elapsed > 0 else 0.0
        cand_speed = speed * 128.0

        if stopped_after_hit:
            status = "stopped after hit"
        elif found_hit:
            status = "completed with hits"
        else:
            status = "completed"

        logger.info(
            "%s: resumed_from=%d processed=%d/%d candidates=%d/%d "
            "targets=%d matches=%d invalid_checksum=%d elapsed=%s "
            "avg_speed=%.1f prefixes/s = %.2f M cand/s",
            status,
            RESUME_FROM,
            processed,
            TOTAL_PREFIXES,
            processed * 128,
            TOTAL_CANDIDATES,
            len(TARGETS),
            total_matches,
            total_invalid,
            fmt_duration(elapsed),
            speed,
            cand_speed / 1e6,
        )

    finally:
        if out is not None:
            out.close()
        logging.shutdown()


if __name__ == "__main__":
    main()
