<script setup>
/**
 * 自写 Mermaid 渲染组件。
 *
 * 为什么不用 vitepress-plugin-mermaid：它对 VitePress 1.6 + mermaid 11 的 peer 版本
 * 已经对不上（插件停在 mermaid ^10），而本站要求「产物自包含、运行时不走 CDN」，
 * 所以这里直接 dynamic import 本地 node_modules 里的 mermaid，mermaid 会被打进
 * 站点自己的 chunk，离线可用。
 *
 * code 由 .vitepress/config.mts 的 fence 规则传入（base64），避免中文/引号/箭头
 * 破坏 HTML 属性。
 */
import { nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useData } from 'vitepress'

const props = defineProps({
  code: { type: String, required: true },
})

const { isDark } = useData()
const host = ref(null)
const failed = ref(false)
const errorText = ref('')

let seq = 0
let resizeObs = null

function decodeBase64(b64) {
  try {
    const bin = atob(b64)
    const bytes = new Uint8Array(bin.length)
    for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i)
    return new TextDecoder('utf-8').decode(bytes)
  } catch (e) {
    return ''
  }
}

async function draw() {
  if (!host.value) return
  const source = decodeBase64(props.code)
  const mySeq = ++seq
  failed.value = false
  errorText.value = ''
  try {
    const mermaid = (await import('mermaid')).default
    mermaid.initialize({
      startOnLoad: false,
      securityLevel: 'strict',
      theme: isDark.value ? 'dark' : 'default',
      fontFamily: 'var(--vp-font-family-base)',
    })
    const id = `llmrec-mmd-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`
    const { svg } = await mermaid.render(id, source)
    if (mySeq !== seq || !host.value) return
    host.value.innerHTML = svg
    await nextTick()
    bindResize()
  } catch (err) {
    if (mySeq !== seq) return
    failed.value = true
    errorText.value = (err && err.message ? err.message : String(err)) + '\n\n' + source
  }
}

function bindResize() {
  const svg = host.value && host.value.querySelector('svg')
  if (!svg) return
  // 记住 Mermaid 给出的原始宽度，按容器宽度等比缩放（移动端可读）
  const raw = svg.getAttribute('width')
  if (raw && raw.endsWith('px')) svg.dataset.baseWidth = parseFloat(raw)
  if (resizeObs) resizeObs.disconnect()
  resizeObs = new ResizeObserver(() => {
    const base = parseFloat(svg.dataset.baseWidth || '0')
    const box = host.value ? host.value.clientWidth : 0
    if (!base || !box) return
    const scale = Math.min(1, box / base)
    svg.style.width = `${Math.round(base * scale)}px`
    svg.style.height = 'auto'
  })
  resizeObs.observe(host.value)
}

onMounted(draw)
watch(isDark, () => draw())
onBeforeUnmount(() => {
  if (resizeObs) resizeObs.disconnect()
})
</script>

<template>
  <div class="mermaid-wrap">
    <div v-if="failed" class="mermaid-error">
      Mermaid 渲染失败（源码如下，便于排查）：
      <pre>{{ errorText }}</pre>
    </div>
    <div v-else ref="host" />
  </div>
</template>