# 怎么记笔记（Obsidian + 本站发布）

这一页是**写给主人自己看的操作手册**：从「读到一篇东西」到「它出现在站点上」的整条路。
站点只负责展示，写作全在 Obsidian 里完成。

- 笔记目录（vault）：`docs/reading/`
- 模板：`docs/reading/_TEMPLATE.md`
- 线上位置：<https://city-go.github.io/llmrec/reading/>

## 一、Obsidian 侧

### 1. 把 vault 指到仓库的 `docs/reading/`

1. Obsidian → 左下角仓库切换器 → **打开本地仓库 / Open folder as vault**。
2. 选到仓库里的 `docs/reading/` 这一层（不是仓库根，也不是 `docs/`）：
   ```
   C:\...\llmrec\docs\reading
   ```
3. 打开后，左侧文件列表里应该能看到 `_TEMPLATE.md`、`index.md` 和已有的笔记。

> Obsidian 会在 vault 根写一个 `.obsidian/`（还有回收站 `.trash/`）用来存自己的工作区配置。
> 这两个目录已经在仓库 `.gitignore` 里排除，**不会**被提交、也不会被发布。
> 如果你在别处又建了 vault，记得同样别让它的配置进仓库。

### 2. 把 `_TEMPLATE.md` 设为模板

1. 设置 → **核心插件** → 打开「模板 / Templates」。
2. 「模板文件夹位置」选 **vault 根目录**——因为 vault 就是 `docs/reading/`，根目录里正好是 `_TEMPLATE.md`。
   （有的版本下拉里根目录显示为 `/`；如果选不到根，用 Templater 插件把模板文件直接指到 `_TEMPLATE.md`，
   或者把模板文件夹设成 `_templates/` 再放一份副本，效果一样。）
3. 新建笔记后，`Ctrl+P` → **插入模板** → 选 `_TEMPLATE`，frontmatter 和三段正文就都出来了。

**文件名**用 `YYYY-MM-DD-短标题.md`（例：`2026-12-21-xiaomaishu-ch4.md`）。
日期放最前面，是为了文件名一排序就是时间倒序。

### 3. 用 Web Clipper 剪网页

1. 浏览器装 **Obsidian Web Clipper**（Chrome / Edge / Firefox / Safari 都有官方扩展）。
2. 扩展设置 → **新建模板**，名字叫「阅读笔记」。模板里有四块：**Note name / Note location /
   Properties / Note content**，按下面填。

**Properties（属性）**——这几项就是笔记 frontmatter 的字段：

- `title` ← <code v-pre>{{title}}</code>（网页标题）
- `source` ← <code v-pre>{{site}}</code>（站点名/出版方；取不到就手填书名）
- `url` ← <code v-pre>{{url}}</code>（当前页 URL）
- `read_at` ← <code v-pre>{{date|date:"YYYY-MM-DD"}}</code>（剪藏当天）
- `tags` ← `[reading, recsys]`（固定写死，按需改）
- `status` ← `在读`（之后手动改成「读完 / 待复看」）

**Note content（正文）**只放三段骨架，剪完自己往里写：

```markdown
## 这篇讲了什么（3 行内）

- 
- 
- 

## 我拿得走的三点

1. 
2. 
3. 

## 没看懂或想验证的

- 
```

3. 剪的时候，扩展底部 **Footer** 里：**Vault** 选 `reading` 这个库；**Folder** 留空——
   vault 根就是 `docs/reading/`，留空即落在这里。想分子目录再填（例如 `papers`），
   但 vault 根不动的原则别破。
4. 剪完回 Obsidian，把文件名改成 `YYYY-MM-DD-短标题.md`，填 `status`，把三段写完。
   网页正文不用整段搬进来——**抄原文不叫笔记**。

## 二、发布侧

写完、本地预览没问题，就推：

```bash
git add docs/reading && git commit -m "notes: 2026-12-21 小麦书第 4 章" && git push
```

推上 `main` 之后，GitHub Actions（`.github/workflows/deploy.yml`）会自动构建并部署到 GitHub Pages，
**几分钟后**出现在 <https://city-go.github.io/llmrec/reading/>。

新增一篇之后，还有两处手工维护（本站不自动扫目录）：

1. `docs/reading/index.md` 的「笔记列表」表格最上面加一行；
2. `docs/.vitepress/config.mts` 里 `/reading/` 分组加一条侧边栏链接。

## 三、一条硬警告：这个站是公开的

**本站是 GitHub Pages，公开可访问。`docs/reading/` 一旦提交、推送，全世界都能看到，也会被搜索引擎收录。**

所以：

- **凡是不能公开的内容，一律不要放这里**——私人评价、还没发表的想法、别人告诉你的信息、
  带真实姓名/联系方式/内部数据的片段。
- 那些内容另建一个**仓库之外**的 vault，例如：
  ```
  C:\Users\<你>\Documents\ReadingPrivate
  ```
  它在 `llmrec` 仓库之外，不会被提交、不会被发布。私密的写在那边，能公开的才拷过来。
- 已经推上去才发现写错了：`git rm` 只能从**最新**版本删掉，**历史记录和已缓存/已被收录的副本删不干净**。
  当真敏感的话按「已经泄露」处理（改密码、换内容、必要时重写历史），别指望删文件就没事。

## 四、命令速查

```bash
# 本地写的时候实时预览：http://localhost:5173/llmrec/reading/
npm run docs:dev

# 提交前先验证能构建（CI 失败通常就卡在这一步）
npm run docs:build

# 看清改了什么，再提交
git status --short
git diff -- docs/reading/

# 发布
git add docs/reading && git commit -m "notes: <日期> <标题>" && git push

# 某个文件到底有没有被 .gitignore 吞掉？（有输出=被忽略；无输出且退出码 1=没被忽略）
git check-ignore -v --no-index docs/reading/<文件>.md

# 确实被忽略了，但仍要入库
git add -f <path>
```

## 五、常见问题

**Q：改了 `docs/reference/commands.md`，`git add` 之后看不到？**
仓库 `.gitignore` 第 50 行有一条 `COMMANDS.md`，在这台**大小写不敏感**的 Windows 上会被用来匹配
`docs/reference/commands.md`（实测 `git check-ignore -v --no-index docs/reference/commands.md`
输出 `.gitignore:50:COMMANDS.md`）。这个文件当年就是靠 `git add -f` 强制入库的，
**已经跟踪的文件照常 `git add` 就行**（忽略规则只拦未跟踪文件）。
但如果你**新建**一个会被它吞掉的文件，`git status` 里根本看不见，必须 `git add -f`。

**Q：为什么站点的图表数据不在 `docs/data/`，而在 `docs/.vitepress/site-data/`？**
`.gitignore` 的 `data/` 会匹配**任意层级**的 `data` 目录。当年把数据放在 `docs/data/` 就被整目录忽略了，
CI 构建直接缺文件——所以数据改放 `docs/.vitepress/site-data/`。同理，别在 `docs/` 下新建叫 `data` 的文件夹。

**Q：`docs/reading/` 会被 `.gitignore` 误伤吗？**
不会。已经逐个文件确认过（`index.md`、`_TEMPLATE.md`、示例笔记的 `git check-ignore` 都不命中）。
以后新增笔记也建议按上面那条 `git check-ignore` 命令自查一次。

**Q：本地 `npm run docs:build` 报 `spawn EPERM` 或 `esbuild ... Access is denied`？**
是残留的临时目录/子进程锁，跟笔记内容无关：

```powershell
# 1) 清掉残留的 esbuild 临时目录
Remove-Item "$env:LOCALAPPDATA\Temp\esbuild-*" -Recurse -Force -ErrorAction SilentlyContinue
# 2) 清掉 Vite 缓存
Remove-Item "node_modules\.vite" -Recurse -Force -ErrorAction SilentlyContinue
```

本机实测最稳的一招是**把临时目录指到仓库里**再构建（沙箱/杀软锁住 `%TEMP%` 时尤其有效）：

```powershell
$env:TEMP = "$PWD\.build-tmp"; $env:TMP = $env:TEMP
npm run docs:build
```

**Q：文件明明在，页面却 404？**
三个常见原因：① 文件名大小写和链接对不上（Linux CI 大小写敏感，Windows 不敏感，本地正常≠线上正常）；
② 忘了在 `config.mts` 的侧边栏加链接（404 不会因此发生，但页面上找不到入口）；
③ 文件以 `_` 开头——`_TEMPLATE.md` 是特意用 `srcExclude` 排除的，**不要拿它当正文发布**。

**Q：剪藏下来一堆网页正文，都是垃圾怎么办？**
Web Clipper 的正文区只留模板里的三段骨架，抓到的原文用不上的就删。这个站的笔记只保留
「3 行内讲什么 + 拿走的三点 + 没看懂/想验证」，其余一律不留——**抄下来不等于读懂**。

## 相关

- [阅读笔记](/reading/) —— 列表入口
- [外部资源导读](/reference/external) —— 去哪儿读
- [02 · 语义 ID 与 RQ-VAE](/guide/02-semantic-id) —— 示例笔记对应的正文
- [10 · 模型解剖](/guide/10-model-anatomy) —— 示例笔记里引用的参数分布
