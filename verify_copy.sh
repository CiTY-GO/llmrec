#!/usr/bin/env bash
# 比较「原始目录」和「工作副本」是否真的一致，并检查副本里有没有软链接。
#
# 为什么需要这个：多模态推荐项目动辄几十 G 的权重和样本，通常的做法是原地改代码，
# 那样既毁了原始基线，也说不清结果到底是哪版代码跑出来的。我习惯先整体复制一份，
# 再在副本里改；这个脚本用来证明「副本是干净的、原版没被碰过」。
#
# 用法:
#   bash verify_copy.sh <源目录> <副本目录> [--deep]
#
# --deep 会额外对全部文件做一次 md5 全量比对（慢，几十 G 会跑很久）。

set -uo pipefail

SRC="${1:-}"
DST="${2:-}"
DEEP="${3:-}"

if [ -z "$SRC" ] || [ -z "$DST" ]; then
  echo "用法: bash verify_copy.sh <源目录> <副本目录> [--deep]" >&2
  exit 2
fi
[ -d "$SRC" ] || { echo "源目录不存在: $SRC" >&2; exit 2; }
[ -d "$DST" ] || { echo "副本目录不存在: $DST" >&2; exit 2; }

echo "================ 1. 目录与容量 ================"
ls -ld "$SRC" "$DST"
echo "src bytes: $(du -sb "$SRC" | cut -f1)"
echo "dst bytes: $(du -sb "$DST" | cut -f1)"

echo
echo "================ 2. 文件/目录/软链接计数 ================"
echo "src files=$(find "$SRC" -type f | wc -l) dirs=$(find "$SRC" -type d | wc -l) links=$(find "$SRC" -type l | wc -l)"
echo "dst files=$(find "$DST" -type f | wc -l) dirs=$(find "$DST" -type d | wc -l) links=$(find "$DST" -type l | wc -l)"

echo
echo "================ 3. 相对路径 + 大小清单比对 ================"
(cd "$SRC" && find . -type f -printf '%s\t%p\n' | LC_ALL=C sort) > /tmp/_vfy_src.txt
(cd "$DST" && find . -type f -printf '%s\t%p\n' | LC_ALL=C sort) > /tmp/_vfy_dst.txt
if diff -q /tmp/_vfy_src.txt /tmp/_vfy_dst.txt >/dev/null; then
  echo "PATH+SIZE: 一致（$(wc -l < /tmp/_vfy_src.txt) 个文件）"
else
  echo "PATH+SIZE: 不一致"
  diff /tmp/_vfy_src.txt /tmp/_vfy_dst.txt | head -40
fi

echo
echo "================ 4. 软链接检查（防回写） ================"
n=$(find "$DST" -type l | wc -l)
echo "副本内软链接数 = $n"
if [ "$n" -ne 0 ]; then
  echo "注意：以下软链接如果指向源目录，训练时的写入会直接改到源目录："
  find "$DST" -type l -printf '%p -> %l\n'
else
  echo "OK：副本内没有任何软链接，写入不会穿透回源目录"
fi

echo
echo "================ 5. 代码/文本文件 md5 ================"
(cd "$SRC" && find . -type f \( -name '*.py' -o -name '*.sh' -o -name '*.json' -o -name '*.md' -o -name '*.txt' -o -name '*.yaml' -o -name '*.yml' \) -print0 \
  | LC_ALL=C sort -z | xargs -0 md5sum) > /tmp/_vfy_src_md5.txt 2>/dev/null
(cd "$DST" && find . -type f \( -name '*.py' -o -name '*.sh' -o -name '*.json' -o -name '*.md' -o -name '*.txt' -o -name '*.yaml' -o -name '*.yml' \) -print0 \
  | LC_ALL=C sort -z | xargs -0 md5sum) > /tmp/_vfy_dst_md5.txt 2>/dev/null
if diff -q /tmp/_vfy_src_md5.txt /tmp/_vfy_dst_md5.txt >/dev/null; then
  echo "CODE MD5: 一致（$(wc -l < /tmp/_vfy_src_md5.txt) 个文件）"
else
  echo "CODE MD5: 不一致（如果这是你在副本里改过代码，属预期）"
  diff /tmp/_vfy_src_md5.txt /tmp/_vfy_dst_md5.txt | head -20
fi

if [ "$DEEP" = "--deep" ]; then
  echo
  echo "================ 6. 全量 md5 深度核验 ================"
  (cd "$SRC" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -P 4 -n 20 md5sum) > /tmp/_vfy_src_all.txt 2>/dev/null
  (cd "$DST" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -P 4 -n 20 md5sum) > /tmp/_vfy_dst_all.txt 2>/dev/null
  if diff -q /tmp/_vfy_src_all.txt /tmp/_vfy_dst_all.txt >/dev/null; then
    echo "FULL MD5: 一致（$(wc -l < /tmp/_vfy_src_all.txt) 个文件）"
  else
    echo "FULL MD5: 不一致"
    diff /tmp/_vfy_src_all.txt /tmp/_vfy_dst_all.txt | head -20
  fi
fi

echo
echo "DONE"
