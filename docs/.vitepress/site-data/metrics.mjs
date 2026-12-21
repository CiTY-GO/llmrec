/**
 * 站点所有交互图表/表格共用的数字（单一数据源）。
 *
 * 全部取自仓库现有文档，任何一处改动都必须同步回执的出处：
 * - docs/NOTES_official_1m.md §1（划分、候选池、覆盖率、Score 定义）
 * - docs/NOTES_official_1m.md §8.1（双口径分母）
 * - docs/NOTES_official_1m.md §8.2（每轮曲线，valid 口径）
 * - docs/NOTES_official_1m.md §8.3（最终 test，最佳轮 ep10）
 * - docs/NOTES_official_1m.md §8.4（公开水位对照）
 *
 * 注意 1：`score` 不是笔记里的原始列，是按笔记 §1 给的官方初赛口径
 *         Score = 0.31 × HR@10 + 0.69 × NDCG@10 计算出来的。
 *         用它复算 §8.3 的 test 两行，得到 0.019270 / 0.023865，与笔记逐位一致，
 *         所以同一公式用在 §8.2 的每轮曲线上是可信的。
 * 注意 2：§8.2 的曲线是 **valid** 上的每轮指标，最终 test 只在 ep10 评一次（§8.3）。
 *         不要把这张表读成 "test 的 10 轮曲线"。
 * 注意 3：strict 口径的 per-epoch median_rank 笔记没有记录，所以是 null，
 *         图表里只画 pool_only 的中位排名，不臆造数字。
 */

export const SPLIT = {
  seed: 2026,
  train: 944950,
  valid: 19601,
  test: 19602,
  hash: 'blake2b(user_id) 96/2/2',
}

export const POOL = {
  total: 660000,
  warm: 511029,
  cold: 148971,
  warmShare: 0.774,
  coldShare: 0.2257,
  mmHit: 635719,
}

export const COVERAGE = {
  valid: 0.8021,
  validOutOfPool: 3880,
  validPoolUsers: 15721,
  test: 0.8075,
  testPrecise: 0.807469,
  testOutOfPool: 3774,
  testPoolUsers: 15828,
}

/** 最终 test（最佳轮 = ep10），两种口径用同一次排名、只换分母。 §8.3 */
export const TEST = {
  epoch: 10,
  strict: {
    hr10: 0.030048,
    ndcg10: 0.014428,
    score: 0.01927,
    medianRank: 2192.5,
    users: 19602,
    note: '库外目标计入分母，必然算未命中',
  },
  pool: {
    hr10: 0.037213,
    ndcg10: 0.017868,
    score: 0.023865,
    medianRank: 1122,
    users: 15828,
    note: '只算目标在 660,000 池内的用户',
  },
}

/** 每轮曲线（valid 口径），§8.2 / logs/full_opt4.log */
export const EPOCHS = [
  { ep: 1, trainLoss: 0.4691, strict: { hr10: 0.011428, ndcg10: 0.005430, score: 0.007289, medianRank: null }, pool: { hr10: 0.014248, ndcg10: 0.006770, score: 0.009088, medianRank: 3542 } },
  { ep: 2, trainLoss: 0.2525, strict: { hr10: 0.019642, ndcg10: 0.009418, score: 0.012587, medianRank: null }, pool: { hr10: 0.024490, ndcg10: 0.011743, score: 0.015695, medianRank: 1993 } },
  { ep: 3, trainLoss: 0.1967, strict: { hr10: 0.021581, ndcg10: 0.010392, score: 0.013861, medianRank: null }, pool: { hr10: 0.026907, ndcg10: 0.012957, score: 0.017281, medianRank: 1575 } },
  { ep: 4, trainLoss: 0.1653, strict: { hr10: 0.022499, ndcg10: 0.010928, score: 0.014515, medianRank: null }, pool: { hr10: 0.028052, ndcg10: 0.013625, score: 0.018097, medianRank: 1436 } },
  { ep: 5, trainLoss: 0.1456, strict: { hr10: 0.024233, ndcg10: 0.011836, score: 0.015679, medianRank: null }, pool: { hr10: 0.030214, ndcg10: 0.014757, score: 0.019549, medianRank: 1298 } },
  { ep: 6, trainLoss: 0.1313, strict: { hr10: 0.024948, ndcg10: 0.011998, score: 0.016012, medianRank: null }, pool: { hr10: 0.031105, ndcg10: 0.014959, score: 0.019964, medianRank: 1232 } },
  { ep: 7, trainLoss: 0.1207, strict: { hr10: 0.027907, ndcg10: 0.013372, score: 0.017878, medianRank: null }, pool: { hr10: 0.034794, ndcg10: 0.016672, score: 0.022290, medianRank: 1162 } },
  { ep: 8, trainLoss: 0.1121, strict: { hr10: 0.027805, ndcg10: 0.013946, score: 0.018242, medianRank: null }, pool: { hr10: 0.034667, ndcg10: 0.017388, score: 0.022744, medianRank: 1125 } },
  { ep: 9, trainLoss: 0.1055, strict: { hr10: 0.031376, ndcg10: 0.014580, score: 0.019787, medianRank: null }, pool: { hr10: 0.039120, ndcg10: 0.018179, score: 0.024671, medianRank: 1107 } },
  { ep: 10, trainLoss: 0.0998, strict: { hr10: 0.030305, ndcg10: 0.015213, score: 0.019892, medianRank: null }, pool: { hr10: 0.037784, ndcg10: 0.018967, score: 0.024800, medianRank: 1057 } },
]

/** 公开水位对照，§8.4 */
export const TIERS = [
  {
    name: '第三方复现的官方 baseline',
    ndcg10: 0.0179,
    protocol: '池内口径（推测）',
    source: 'docs/NOTES_official_1m.md §8.4',
    kind: 'reference',
  },
  {
    name: '我们（官方代码，10 轮，pool_only）',
    ndcg10: 0.017868,
    protocol: '池内口径（同一次排名换分母）',
    source: 'docs/NOTES_official_1m.md §8.4',
    kind: 'ours',
  },
  {
    name: 'OnePiece（初赛第 10，40 层 HSTU+MoE，6 轮）',
    ndcg10: 0.0721,
    protocol: 'full 检索',
    source: 'docs/NOTES_official_1m.md §8.4',
    kind: 'leaderboard',
  },
  {
    name: '进前 10% 的队伍',
    ndcg10: 0.0746,
    protocol: '官方榜单',
    source: 'docs/NOTES_official_1m.md §8.4',
    kind: 'leaderboard',
  },
]

export const CALIBER_LABEL = {
  strict: 'strict（库外入分母）',
  pool: 'pool_only（仅池内用户）',
}