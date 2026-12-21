# 常用命令速查

这一页只放能直接复制的命令。分三块：**站点本身**、**仓库的 Python 侧**、**部署与自查**。

## 1. 站点：环境与脚本

| 项 | 值 |
|---|---|
| 本地 Node | **v18.19.1**（npm 10.2.4） |
| CI Node | **20**（`.github/workflows/deploy.yml` 里 `node-version: 20`） |
| 框架 | VitePress **1.6.4** |
| 数学 | `markdown-it-mathjax3`（VitePress `markdown.math: true` 内部调用，构建期渲染成 SVG） |
| 图表 | `echarts`（自写 `<Chart>` 组件）、`mermaid`（自写 `<Mermaid>` 组件，`dynamic import`） |
| 产物目录 | `docs/.vitepress/dist` |

### 安装依赖：`npm ci`

`npm ci` 会**严格按 `package-lock.json`** 安装，适合 CI 和"和别人对齐环境"的场景：

```bash
npm ci
```

三个前提：

1. `package-lock.json` 必须在仓库里（本站已提交）；
2. `npm ci` 会先删掉已有的 `node_modules/`，不要在正在跑 dev server 的目录里执行；
3. **改了 `package.json` 的依赖后要先 `npm install`** 生成新锁文件，否则 `npm ci` 会因为锁文件不一致直接失败。

只想快速装一下、不在意锁定版本时，用 `npm install`。

### 开发 / 构建 / 预览

```bash
npm run docs:dev       # 本地开发，默认 http://localhost:5173/llmrec/
npm run docs:build     # 构建，产物在 docs/.vitepress/dist
npm run docs:preview   # 用本地静态服务器预览构建结果
```

`docs:dev` 与 `docs:preview` 的地址都带 `base: '/llmrec/'` 前缀，这是 GitHub Pages 项目站的路径。

### 构建耗时

本机（Windows / Node v18.19.1）实测：**约 21–31 s**（端到端墙钟：冷启动 30.9 s，
文件系统已热时 25 s 左右；VitePress 自报 27.3 s / 21.3 s。19 个页面，无缓存直跑）。

想复现计时：

```powershell
Measure-Command { npm run docs:build }
```

### 一个目录约定（改配置前必看）

VitePress 只从**命令的 root**（也就是仓库根）下的 `.vitepress/config` 读配置，所以仓库根有一份
一行 `export { default } from '../docs/.vitepress/config.mts'` 的转出文件；
**真正生效的配置是 `docs/.vitepress/config.mts`**，主题同理（`docs/.vitepress/theme`）。
改配置请改 `docs/` 下的那份，根目录那份不要塞逻辑。

- 站点源文件：`docs/`
- 配置文件：`docs/.vitepress/config.mts`（`base: '/llmrec/'`、`srcDir: 'docs'`）
- 组件：`docs/.vitepress/theme/components/`
- 图表共用数字：`docs/.vitepress/site-data/metrics.mjs`
- 外部资源导读：`docs/reference/external.md`（站内唯一允许出现外部链接的页面，且只放链接与判断，不复制正文）
- 产物：`docs/.vitepress/dist`；缓存：`docs/.vitepress/cache`

## 2. 仓库 Python 侧

这些命令来自 `README.md` §4，需要先把数据放到 `TencentGR_1k/` 或用 `TRAIN_DATA_PATH` 指过去。

```bash
# 环境
conda create -n llmrec python=3.11 -y
conda activate llmrec
pip install -r requirements.txt
python tools/gpu_check.py

# 最小验证（不训练）
python -m unittest discover -s tests -v      # 纯逻辑单测，不需要数据
python selfcheck.py --device cpu             # 数据管线自检，末行 SELFCHECK PASS / FAIL

# 训练（自研基线）
bash run_baseline.sh
TRAIN_DATA_PATH=/path/to/TencentGR_1k GPUS=0 EPOCHS=10 bash run_baseline.sh

# 推理产物 + 评测（两种候选口径）
bash run_infer.sh
bash run_eval.sh
python eval_offline.py --ckpt-dir output_v2/checkpoints/baseline --split test --device cuda

# 可选：RQ-VAE 语义 ID
bash run_rqvae.sh
python main.py ... --use_rqvae 1 --run_name baseline_rqvae
```

产物位置（`README.md` §4.6）：

```text
output_v2/checkpoints/<run_name>/
├─ model.pt          # 最佳轮权重
├─ config.json       # 实际生效的全部参数（推理只认这份）
├─ metrics.json      # 最终指标 + 每轮历史 + 耗时/显存
└─ split_report.json # 时间边界与样本量
```

> `config.json` 是"实际生效值"的唯一真源。想确认 batch size 是 32 还是 64，看这个文件，别猜。

## 3. 部署与自查

### 开启 GitHub Pages（workflow 模式）

```bash
gh api -X POST repos/CiTY-GO/llmrec/pages -f build_type=workflow
# 已存在时改用它
gh api -X PUT repos/CiTY-GO/llmrec/pages -f build_type=workflow
```

workflow 本身在 `.github/workflows/deploy.yml`：Node 20 → `npm ci` → `npm run docs:build` →
`actions/upload-pages-artifact` → `actions/deploy-pages`，触发条件是 `push` 到 `main`，
权限 `pages: write` / `id-token: write`，并带 `concurrency` 防并发。

### 部署后验证

```bash
curl -sS -o /dev/null -w '%{http_code}\n' https://city-go.github.io/llmrec/
curl -sS -o /dev/null -w '%{http_code}\n' https://city-go.github.io/llmrec/guide/08-results.html
```

项目站的页面 URL 带 `.html` 后缀（本站没有开 `cleanUrls`，GitHub Pages 的静态托管靠真实文件名）。

### 提交前自查：不得出现敏感信息

```bash
# 四类模式：内网 IP / token 前缀 / 私钥头 / 家目录路径
# 模式串刻意分成两段拼接，这样「这一页本身」不会被自己的扫描命中
A='10\.[0-9]+\.[0-9]+\.[0-9]+'
B='gh''p_'
C='BEGIN .*PRIVATE'' KEY'
D='/home/[a-z]+/'
grep -rnE "$A|$B|$C|$D" docs/ --exclude-dir=node_modules --exclude-dir=dist --exclude-dir=cache
```

期望输出为空。规则对应任务边界：密钥、token、内网 IP、SSH 别名一律不进站点。
（`node_modules`、构建产物与缓存目录按规则排除。）

### 构建失败的常见原因

| 现象 | 原因 | 处理 |
|---|---|---|
| `spawn EPERM` | 受限沙箱里 esbuild 起不了子进程 | 换一个能起子进程的环境（CI 里没有这个问题） |
| `dead link(s) found` | markdown 里链到了不存在的页面 | 按提示补页面或改用正确的相对路径 |
| `npm ci` 报 lock 不一致 | 改了 `package.json` 没更新锁文件 | 先 `npm install` 再提交 `package-lock.json` |
| 图表空白 | 组件只在客户端初始化 | 确认包在 `<ClientOnly>` 里；看控制台是否有 `mermaid` / `echarts` 报错 |