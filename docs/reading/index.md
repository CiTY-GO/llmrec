# 阅读笔记

这里是**读书 / 读论文时自己写的笔记**，不是教材转述，也不是本站的章节正文。

跟站上其他部分的区别：

- [学习路径](/guide/00-roadmap) 是「按顺序讲这个仓库用得上的东西」；
- 这里是「我读过什么、拿走了什么、哪里没看懂」——**最后一段比前两段重要**。

写法上刻意不做摘要：每篇只留三段——**这篇讲了什么（3 行内）／我拿得走的三点／没看懂或想验证的**。
第三段如果写不出来，说明这次读得不够，或者还没想清楚为什么要读它。

## 笔记列表

按时间倒序，手动维护（新增一篇就往最上面加一行）。

| 日期 | 笔记 | 读的是 | 状态 |
|---|---|---|---|
| 2026-12-21 | [小麦书第 4 章：生成式推荐基础与物品 Token 化](/reading/2026-12-21-xiaomaishu-ch4) | [《深度推荐算法实践》（fun-rec）第 4 章](https://datawhalechina.github.io/fun-rec/chapter_4_gr_basic/index.html) | 读完 |

## 怎么加一篇

1. 复制 [`_TEMPLATE.md`](https://github.com/CiTY-GO/llmrec/blob/main/docs/reading/_TEMPLATE.md)，
   文件名用 `YYYY-MM-DD-短标题.md`，放进 `docs/reading/`。
2. 填 frontmatter 的 `title` / `source` / `url` / `read_at` / `tags` / `status`，正文写三段。
3. 在这个页面的「笔记列表」表格最上面加一行。
4. 侧边栏在 `docs/.vitepress/config.mts` 的 `/reading/` 分组里加一条——手工维护，不自动扫目录。

> 用 Obsidian + Web Clipper 的完整操作（vault 指到哪、模板怎么设、剪完怎么发）见
> [怎么记笔记](/reference/note-workflow)。

## 一条硬警告

**这个站点是公开的**（GitHub Pages）。`docs/reading/` 一旦提交，全世界可见。

凡是不能公开的内容——私人评价、还没发表的想法、别人告诉你的信息——**不要放这里**，
另建一个仓库之外的 vault 写（例如 `文档\ReadingPrivate`），那个不会被发布。
细节见[怎么记笔记](/reference/note-workflow)。