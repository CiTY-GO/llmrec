/**
 * 站点所有交互图表/表格共用的数字（单一数据源）。
 *
 * 全部取自仓库现有文档，任何一处改动都必须同步回执的出处：
 * - docs/NOTES_official_1m.md §1（划分、候选池、覆盖率、Score 定义）
 * - docs/NOTES_official_1m.md §8.1（双口径分母）
 * - docs/NOTES_official_1m.md §8.6（20 轮逐轮曲线 + 最终 test，最佳轮 ep19）
 * - docs/NOTES_official_1m.md §8.3（10 轮最终 test，最佳轮 ep10；仅作历史对照）
 * - docs/NOTES_official_1m.md §8.4（公开水位对照）
 *
 * 注意 1：`score` 在 §8.6 的表里是原始列，直接抄录；§8.3 的 test 两行则按
 *         Score = 0.31 × HR@10 + 0.69 × NDCG@10 计算（0.019270 / 0.023865），
 *         与笔记逐位一致。
 * 注意 2：§8.6 的曲线是 **valid** 上的每轮指标；最终 test 只在最佳轮 ep19 评一次。
 *         不要把这张表读成 "test 的 20 轮曲线"。
 * 注意 3：§8.6 现在记录了 strict 口径的逐轮 median_rank，所以两条口径都能画中位排名。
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
  validPrecise: 0.802051,
  validOutOfPool: 3880,
  validPoolUsers: 15721,
  test: 0.8075,
  testPrecise: 0.807469,
  testOutOfPool: 3774,
  testPoolUsers: 15828,
}

/** 10 轮最终 test（历史对照，最佳轮 = ep10），两种口径用同一次排名。 §8.3 */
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

/** 20 轮最终 test（当前结论，最佳轮 = ep19），两种口径用同一次排名。 §8.6 */
export const TEST_EP19 = {
  epoch: 19,
  strict: {
    hr10: 0.030762,
    ndcg10: 0.014696,
    score: 0.019676,
    medianRank: 1920,
    users: 19602,
    note: '库外目标计入分母，必然算未命中',
  },
  pool: {
    hr10: 0.038097,
    ndcg10: 0.018200,
    score: 0.024368,
    medianRank: 964,
    users: 15828,
    note: '只算目标在 660,000 池内的用户',
  },
}

/** 每轮曲线（valid 口径），§8.6 / logs/full_opt4.log + logs/full_opt5.log */
export const EPOCHS = [
  { ep: 1, trainLoss: 0.4691, strict: { hr10: 0.011428, ndcg10: 0.005430, score: 0.007289, medianRank: 6719 }, pool: { hr10: 0.014248, ndcg10: 0.006770, score: 0.009088, medianRank: 3542 } },
  { ep: 2, trainLoss: 0.2525, strict: { hr10: 0.019642, ndcg10: 0.009418, score: 0.012588, medianRank: 4037 }, pool: { hr10: 0.024490, ndcg10: 0.011743, score: 0.015694, medianRank: 1993 } },
  { ep: 3, trainLoss: 0.1967, strict: { hr10: 0.021581, ndcg10: 0.010392, score: 0.013860, medianRank: 3130 }, pool: { hr10: 0.026907, ndcg10: 0.012957, score: 0.017281, medianRank: 1575 } },
  { ep: 4, trainLoss: 0.1653, strict: { hr10: 0.022499, ndcg10: 0.010928, score: 0.014515, medianRank: 2827 }, pool: { hr10: 0.028052, ndcg10: 0.013625, score: 0.018097, medianRank: 1436 } },
  { ep: 5, trainLoss: 0.1456, strict: { hr10: 0.024233, ndcg10: 0.011836, score: 0.015679, medianRank: 2602 }, pool: { hr10: 0.030214, ndcg10: 0.014757, score: 0.019549, medianRank: 1298 } },
  { ep: 6, trainLoss: 0.1313, strict: { hr10: 0.024948, ndcg10: 0.011998, score: 0.016012, medianRank: 2476 }, pool: { hr10: 0.031105, ndcg10: 0.014959, score: 0.019964, medianRank: 1232 } },
  { ep: 7, trainLoss: 0.1207, strict: { hr10: 0.027907, ndcg10: 0.013372, score: 0.017878, medianRank: 2368 }, pool: { hr10: 0.034794, ndcg10: 0.016672, score: 0.022290, medianRank: 1162 } },
  { ep: 8, trainLoss: 0.1121, strict: { hr10: 0.027805, ndcg10: 0.013946, score: 0.018242, medianRank: 2269 }, pool: { hr10: 0.034667, ndcg10: 0.017388, score: 0.022744, medianRank: 1125 } },
  { ep: 9, trainLoss: 0.1055, strict: { hr10: 0.031376, ndcg10: 0.014580, score: 0.019787, medianRank: 2252 }, pool: { hr10: 0.039120, ndcg10: 0.018179, score: 0.024670, medianRank: 1107 } },
  { ep: 10, trainLoss: 0.0998, strict: { hr10: 0.030305, ndcg10: 0.015213, score: 0.019891, medianRank: 2175 }, pool: { hr10: 0.037784, ndcg10: 0.018967, score: 0.024800, medianRank: 1057 } },
  { ep: 11, trainLoss: 0.0959, strict: { hr10: 0.030049, ndcg10: 0.015289, score: 0.019865, medianRank: 2060 }, pool: { hr10: 0.037466, ndcg10: 0.019063, score: 0.024768, medianRank: 1034 } },
  { ep: 12, trainLoss: 0.0916, strict: { hr10: 0.029794, ndcg10: 0.014494, score: 0.019237, medianRank: 2046 }, pool: { hr10: 0.037148, ndcg10: 0.018071, score: 0.023985, medianRank: 1022 } },
  { ep: 13, trainLoss: 0.0882, strict: { hr10: 0.031070, ndcg10: 0.016103, score: 0.020743, medianRank: 2050 }, pool: { hr10: 0.038738, ndcg10: 0.020077, score: 0.025862, medianRank: 1012 } },
  { ep: 14, trainLoss: 0.0851, strict: { hr10: 0.029998, ndcg10: 0.015000, score: 0.019649, medianRank: 2020 }, pool: { hr10: 0.037402, ndcg10: 0.018702, score: 0.024499, medianRank: 1005 } },
  { ep: 15, trainLoss: 0.0824, strict: { hr10: 0.030458, ndcg10: 0.015237, score: 0.019956, medianRank: 1988 }, pool: { hr10: 0.037975, ndcg10: 0.018998, score: 0.024881, medianRank: 997 } },
  { ep: 16, trainLoss: 0.0799, strict: { hr10: 0.030509, ndcg10: 0.015572, score: 0.020202, medianRank: 2000 }, pool: { hr10: 0.038038, ndcg10: 0.019415, score: 0.025189, medianRank: 1012 } },
  { ep: 17, trainLoss: 0.0779, strict: { hr10: 0.032039, ndcg10: 0.015942, score: 0.020932, medianRank: 1937 }, pool: { hr10: 0.039947, ndcg10: 0.019876, score: 0.026098, medianRank: 964 } },
  { ep: 18, trainLoss: 0.0759, strict: { hr10: 0.032243, ndcg10: 0.015728, score: 0.020848, medianRank: 1915 }, pool: { hr10: 0.040201, ndcg10: 0.019609, score: 0.025993, medianRank: 955 } },
  { ep: 19, trainLoss: 0.0742, strict: { hr10: 0.032651, ndcg10: 0.015941, score: 0.021121, medianRank: 1920 }, pool: { hr10: 0.040710, ndcg10: 0.019875, score: 0.026334, medianRank: 958 } },
  { ep: 20, trainLoss: 0.0726, strict: { hr10: 0.032651, ndcg10: 0.015937, score: 0.021118, medianRank: 1946 }, pool: { hr10: 0.040710, ndcg10: 0.019870, score: 0.026330, medianRank: 973 } },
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
    name: '我们（官方代码，20 轮，pool_only）',
    ndcg10: 0.0182,
    protocol: '池内口径（同一次排名换分母）',
    source: 'docs/NOTES_official_1m.md §8.4 / §8.6',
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