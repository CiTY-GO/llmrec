/**
 * LLMRec 学习网站 —— VitePress 站点配置（唯一真源）。
 *
 * 注意目录约定：VitePress 只会从「命令的 root」下读 `.vitepress/config`，
 * 因此仓库根目录的 `.vitepress/config.mts` 只有一行 re-export，
 * 真正生效的配置就是本文件（root = 仓库根，srcDir = docs）。
 */
import { defineConfig } from 'vitepress'

/** 把 ```mermaid 代码块交给自写的 <Mermaid> 组件渲染（离线、无 CDN）。 */
function mermaidFencePlugin(md) {
  const defaultFence = md.renderer.rules.fence
  md.renderer.rules.fence = (tokens, idx, options, env, self) => {
    const token = tokens[idx]
    const lang = (token.info || '').trim().split(/\s+/)[0]
    if (lang === 'mermaid') {
      // base64 编码避免引号/中文/尖括号破坏属性；组件侧 decodeURIComponent 之外再解码
      const encoded = Buffer.from(token.content, 'utf8').toString('base64')
      return `<ClientOnly><Mermaid code="${encoded}" /></ClientOnly>\n`
    }
    return defaultFence(tokens, idx, options, env, self)
  }
}

export default defineConfig({
  lang: 'zh-CN',
  title: 'LLMRec 学习站',
  titleTemplate: ':title | LLMRec 学习站',
  description:
    '从序列召回到语义 ID 生成：TencentGR 数据集上的推荐系统学习路径、官方 baseline 实跑记录与双口径评测。',

  base: '/llmrec/',
  srcDir: 'docs',
  outDir: 'docs/.vitepress/dist',
  cacheDir: 'docs/.vitepress/cache',

  // 阅读笔记的模板用 Obsidian 新建笔记，不发布成页面（`_` 开头在 VitePress 里不是约定，必须显式排除）
  srcExclude: ['**/_TEMPLATE.md'],

  head: [['link', { rel: 'icon', type: 'image/svg+xml', href: '/llmrec/favicon.svg' }]],

  markdown: {
    // VitePress 内置 math 支持内部调用 markdown-it-mathjax3（服务端渲染成 SVG，无 CDN）
    math: true,
    config: mermaidFencePlugin,
  },

  themeConfig: {
    nav: [
      { text: '学习路径', link: '/guide/00-roadmap' },
      { text: '阅读笔记', link: '/reading/' },
      {
        text: '实验记录',
        items: [
          { text: '结果与水位对照', link: '/guide/08-results' },
          { text: '原始记录索引', link: '/notes/' },
          { text: '修复笔记（原文）', link: '/NOTES_fixes' },
          { text: '官方 1M 实跑（原文）', link: '/NOTES_official_1m' },
        ],
      },
      {
        text: '参考',
        items: [
          { text: '外部资源导读', link: '/reference/external' },
          { text: '怎么记笔记', link: '/reference/note-workflow' },
          { text: '术语表', link: '/reference/glossary' },
          { text: '常用命令速查', link: '/reference/commands' },
        ],
      },
    ],

    sidebar: {
      '/reading/': [
        {
          text: '阅读笔记',
          items: [
            { text: '说明与列表', link: '/reading/' },
            {
              text: '2026-12-21 · 小麦书第 4 章：物品 Token 化',
              link: '/reading/2026-12-21-xiaomaishu-ch4',
            },
          ],
        },
        {
          text: '怎么记笔记',
          items: [{ text: 'Obsidian + 发布流程', link: '/reference/note-workflow' }],
        },
        {
          text: '相关章节',
          items: [
            { text: '02 · 语义 ID 与 RQ-VAE', link: '/guide/02-semantic-id' },
            { text: '10 · 模型解剖', link: '/guide/10-model-anatomy' },
          ],
        },
        {
          text: '参考',
          items: [
            { text: '外部资源导读', link: '/reference/external' },
            { text: '术语表', link: '/reference/glossary' },
            { text: '常用命令速查', link: '/reference/commands' },
          ],
        },
      ],
      '/guide/': [
        {
          text: '学习路径',
          items: [
            { text: '00 · 学习路线图', link: '/guide/00-roadmap' },
            { text: '01 · 推荐系统基础', link: '/guide/01-recsys-101' },
            { text: '02 · 语义 ID 与 RQ-VAE', link: '/guide/02-semantic-id' },
            { text: '03 · 数据集与候选池', link: '/guide/03-dataset' },
            { text: '04 · 基线代码走读', link: '/guide/04-baseline-code' },
            { text: '10 · 模型解剖（259.7M 参数）', link: '/guide/10-model-anatomy' },
            { text: '05 · 训练：损失与内存', link: '/guide/05-training' },
            { text: '06 · 评测：指标与口径', link: '/guide/06-evaluation' },
            { text: '07 · 排查手册', link: '/guide/07-debug-playbook' },
            { text: '08 · 实验结果与水位', link: '/guide/08-results' },
            { text: '09 · 下一步与论文', link: '/guide/09-next-steps' },
          ],
        },
        {
          text: '参考',
          items: [
            { text: '外部资源导读', link: '/reference/external' },
            { text: '怎么记笔记', link: '/reference/note-workflow' },
            { text: '术语表', link: '/reference/glossary' },
            { text: '常用命令速查', link: '/reference/commands' },
          ],
        },
      ],
      '/notes/': [
        {
          text: '原始记录',
          items: [
            { text: '记录索引', link: '/notes/' },
            { text: '修复笔记入口', link: '/notes/notes-fixes' },
            { text: '官方 1M 实跑入口', link: '/notes/notes-official-1m' },
          ],
        },
        {
          text: '原文',
          items: [
            { text: 'NOTES_fixes.md', link: '/NOTES_fixes' },
            { text: 'NOTES_official_1m.md', link: '/NOTES_official_1m' },
          ],
        },
        {
          text: '参考',
          items: [
            { text: '外部资源导读', link: '/reference/external' },
            { text: '怎么记笔记', link: '/reference/note-workflow' },
            { text: '术语表', link: '/reference/glossary' },
            { text: '常用命令速查', link: '/reference/commands' },
          ],
        },
      ],
      '/reference/': [
        {
          text: '参考',
          items: [
            { text: '外部资源导读', link: '/reference/external' },
            { text: '怎么记笔记', link: '/reference/note-workflow' },
            { text: '术语表', link: '/reference/glossary' },
            { text: '常用命令速查', link: '/reference/commands' },
          ],
        },
        {
          text: '学习路径',
          items: [
            { text: '00 · 学习路线图', link: '/guide/00-roadmap' },
            { text: '阅读笔记', link: '/reading/' },
            { text: '08 · 实验结果与水位', link: '/guide/08-results' },
            { text: '09 · 下一步与论文', link: '/guide/09-next-steps' },
          ],
        },
      ],
    },

    search: {
      provider: 'local',
      options: {
        // 中文没有空格分词：中文串按「二元组」切（单字串保留单字），英文/数字按词切。
        // VitePress 会把函数序列化成 _vp-fn_ 并在浏览器端还原，所以这里必须写成自包含表达式。
        miniSearch: {
          options: {
            tokenize: (text) => {
              const parts = text.match(/[\u4e00-\u9fff]+|[a-zA-Z0-9_.@#-]+/g) || []
              const out = []
              for (const part of parts) {
                if (/[\u4e00-\u9fff]/.test(part)) {
                  if (part.length === 1) {
                    out.push(part)
                  } else {
                    for (let i = 0; i + 1 < part.length; i += 1) out.push(part.slice(i, i + 2))
                  }
                } else {
                  out.push(part.toLowerCase())
                }
              }
              return out
            },
          },
        },
        translations: {
          button: { buttonText: '搜索', buttonAriaLabel: '搜索文档' },
          modal: {
            noResultsText: '没有匹配结果',
            resetButtonTitle: '清除条件',
            footer: {
              selectText: '打开',
              navigateText: '切换',
              closeText: '关闭',
            },
          },
        },
      },
    },

    docFooter: { prev: '上一章', next: '下一章' },
    outline: { level: [2, 3], label: '本页目录' },
    darkModeSwitchLabel: '外观',
    lightModeSwitchTitle: '切换到浅色',
    darkModeSwitchTitle: '切换到深色',
    sidebarMenuLabel: '目录',
    returnToTopLabel: '回到顶部',
    lastUpdated: { text: '最后更新' },
    footer: {
      message: '内容取自 CiTY-GO/llmrec 仓库的 README、docs/NOTES_*.md 与代码本身',
      copyright: '文档站 · 不使用任何外部 CDN 与统计脚本',
    },
  },
})
