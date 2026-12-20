import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from dataset import save_emb


class RMSNorm(torch.nn.Module):
    """均方根层归一化。"""

    def __init__(self, hidden_size, eps=1e-8):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


class FlashMultiHeadAttention(torch.nn.Module):
    def __init__(self, hidden_units, num_heads, dropout_rate):
        super().__init__()
        self.hidden_units = hidden_units
        self.num_heads = num_heads
        self.head_dim = hidden_units // num_heads
        self.dropout_rate = dropout_rate
        assert hidden_units % num_heads == 0, "hidden_units must be divisible by num_heads"

        self.q_linear = torch.nn.Linear(hidden_units, hidden_units)
        self.k_linear = torch.nn.Linear(hidden_units, hidden_units)
        self.v_linear = torch.nn.Linear(hidden_units, hidden_units)
        self.out_linear = torch.nn.Linear(hidden_units, hidden_units)

    def forward(self, query, key, value, attn_mask=None):
        batch_size, seq_len, _ = query.size()
        Q = self.q_linear(query)
        K = self.k_linear(key)
        V = self.v_linear(value)

        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        if hasattr(F, 'scaled_dot_product_attention'):
            attn_output = F.scaled_dot_product_attention(
                Q, K, V, dropout_p=self.dropout_rate if self.training else 0.0,
                attn_mask=attn_mask.unsqueeze(1)
            )
        else:
            scale = (self.head_dim) ** -0.5
            scores = torch.matmul(Q, K.transpose(-2, -1)) * scale
            if attn_mask is not None:
                scores.masked_fill_(attn_mask.unsqueeze(1).logical_not(), float('-inf'))
            attn_weights = F.softmax(scores, dim=-1)
            attn_weights = F.dropout(attn_weights, p=self.dropout_rate, training=self.training)
            attn_output = torch.matmul(attn_weights, V)

        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_units)
        return self.out_linear(attn_output), None


class PointWiseFeedForward(torch.nn.Module):
    def __init__(self, hidden_units, dropout_rate):
        super().__init__()
        self.conv1 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout1 = torch.nn.Dropout(p=dropout_rate)
        self.relu = torch.nn.ReLU()
        self.conv2 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout2 = torch.nn.Dropout(p=dropout_rate)

    def forward(self, inputs):
        outputs = self.dropout2(self.conv2(self.relu(self.dropout1(self.conv1(inputs.transpose(-1, -2))))))
        return outputs.transpose(-1, -2)


class BaselineModel(torch.nn.Module):
    """Transformer 末位对比学习基线（4 层 4 头 / hidden=64 / InfoNCE）。"""

    def __init__(self, user_num, item_num, feat_statistics, feat_types, args):
        super().__init__()
        self.user_num = user_num
        self.item_num = item_num
        self.dev = args.device
        self.norm_first = args.norm_first
        self.maxlen = args.maxlen
        self._feat_types = feat_types

        if args.norm_type == 'rmsnorm':
            NormLayer = RMSNorm
        else:
            NormLayer = torch.nn.LayerNorm
        self.norm_type_used = args.norm_type

        self.item_emb = torch.nn.Embedding(self.item_num + 1, args.hidden_units, padding_idx=0)
        self.user_emb = torch.nn.Embedding(self.user_num + 1, args.hidden_units, padding_idx=0)
        self.pos_emb = torch.nn.Embedding(2 * args.maxlen + 2, args.hidden_units, padding_idx=0)
        self.emb_dropout = torch.nn.Dropout(p=args.dropout_rate)
        self.sparse_emb = torch.nn.ModuleDict()
        self.emb_transform = torch.nn.ModuleDict()

        self.attention_layernorms = torch.nn.ModuleList()
        self.attention_layers = torch.nn.ModuleList()
        self.forward_layernorms = torch.nn.ModuleList()
        self.forward_layers = torch.nn.ModuleList()

        self._init_feat_info(feat_statistics, feat_types)

        userdim = args.hidden_units * (len(self.USER_SPARSE_FEAT) + 1 + len(self.USER_ARRAY_FEAT)) + len(
            self.USER_CONTINUAL_FEAT
        )
        itemdim = (
            args.hidden_units * (len(self.ITEM_SPARSE_FEAT) + 1 + len(self.ITEM_ARRAY_FEAT))
            + len(self.ITEM_CONTINUAL_FEAT)
            + args.hidden_units * len(self.ITEM_EMB_FEAT)
        )
        self.userdnn = torch.nn.Linear(userdim, args.hidden_units)
        self.itemdnn = torch.nn.Linear(itemdim, args.hidden_units)
        self.last_layernorm = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)

        for _ in range(args.num_blocks):
            self.attention_layernorms.append(NormLayer(args.hidden_units, eps=1e-8))
            self.attention_layers.append(
                FlashMultiHeadAttention(args.hidden_units, args.num_heads, args.dropout_rate)
            )
            self.forward_layernorms.append(NormLayer(args.hidden_units, eps=1e-8))
            self.forward_layers.append(PointWiseFeedForward(args.hidden_units, args.dropout_rate))

        for k in self.USER_SPARSE_FEAT:
            self.sparse_emb[k] = torch.nn.Embedding(self.USER_SPARSE_FEAT[k] + 1, args.hidden_units, padding_idx=0)
        for k in self.ITEM_SPARSE_FEAT:
            self.sparse_emb[k] = torch.nn.Embedding(self.ITEM_SPARSE_FEAT[k] + 1, args.hidden_units, padding_idx=0)
        for k in self.ITEM_ARRAY_FEAT:
            self.sparse_emb[k] = torch.nn.Embedding(self.ITEM_ARRAY_FEAT[k] + 1, args.hidden_units, padding_idx=0)
        for k in self.USER_ARRAY_FEAT:
            self.sparse_emb[k] = torch.nn.Embedding(self.USER_ARRAY_FEAT[k] + 1, args.hidden_units, padding_idx=0)
        for k in self.ITEM_EMB_FEAT:
            self.emb_transform[k] = torch.nn.Linear(self.ITEM_EMB_FEAT[k], args.hidden_units)

        self._tables_ready = False

    def _init_feat_info(self, feat_statistics, feat_types):
        self.USER_SPARSE_FEAT = {k: feat_statistics[k] for k in feat_types['user_sparse']}
        self.USER_CONTINUAL_FEAT = list(feat_types['user_continual'])
        self.ITEM_SPARSE_FEAT = {k: feat_statistics[k] for k in feat_types['item_sparse']}
        self.ITEM_CONTINUAL_FEAT = list(feat_types['item_continual'])
        self.USER_ARRAY_FEAT = {k: feat_statistics[k] for k in feat_types['user_array']}
        self.ITEM_ARRAY_FEAT = {k: feat_statistics[k] for k in feat_types['item_array']}
        from dataset import SHAPE_DICT
        self.ITEM_EMB_FEAT = {k: SHAPE_DICT[k] for k in feat_types['item_emb']}

    # ------------------------------------------------------------- 候选查表
    def set_feature_tables(self, tables):
        """把 corpus 预先算好的 item 特征查表注册成 buffer（不参与 state_dict）。"""
        for k, arr in tables["sparse"].items():
            self.register_buffer(f"tbl_sparse_{k}", torch.from_numpy(np.asarray(arr)), persistent=False)
        for k, arr in tables["array"].items():
            self.register_buffer(f"tbl_array_{k}", torch.from_numpy(np.asarray(arr)), persistent=False)
        for k, arr in tables["continual"].items():
            self.register_buffer(f"tbl_continual_{k}", torch.from_numpy(np.asarray(arr)), persistent=False)
        for k, arr in tables["emb"].items():
            self.register_buffer(f"tbl_emb_{k}", torch.from_numpy(np.asarray(arr)), persistent=False)
        self._tables_ready = True

    def _tbl(self, kind, feat_id):
        return self._buffers[f"tbl_{kind}_{feat_id}"]

    def encode_item_ids(self, ids):
        """[*, ] item re-id -> [*, hidden] 的 item 向量（与 feat2emb(include_user=False) 等价）。"""
        assert self._tables_ready, "先调用 set_feature_tables()"
        ids = ids.long().to(self.dev)
        parts = [self.item_emb(ids)]
        for k in self.ITEM_SPARSE_FEAT:
            parts.append(self.sparse_emb[k](self._tbl("sparse", k)[ids]))
        for k in self.ITEM_ARRAY_FEAT:
            parts.append(self.sparse_emb[k](self._tbl("array", k)[ids]).sum(-2))
        for k in self.ITEM_CONTINUAL_FEAT:
            parts.append(self._tbl("continual", k)[ids].unsqueeze(-1))
        for k in self.ITEM_EMB_FEAT:
            parts.append(self.emb_transform[k](self._tbl("emb", k)[ids]))
        x = torch.cat(parts, dim=-1)
        return torch.relu(self.itemdnn(x))

    # ------------------------------------------------------------- 序列编码
    def feat2tensor(self, seq_feature, k):
        batch_size = len(seq_feature)
        if k in self.ITEM_ARRAY_FEAT or k in self.USER_ARRAY_FEAT:
            max_array_len = 0
            max_seq_len = 0
            for i in range(batch_size):
                seq_data = [item[k] for item in seq_feature[i]]
                max_seq_len = max(max_seq_len, len(seq_data))
                max_array_len = max(max_array_len, max(len(item_data) for item_data in seq_data))
            batch_data = np.zeros((batch_size, max_seq_len, max_array_len), dtype=np.int64)
            for i in range(batch_size):
                seq_data = [item[k] for item in seq_feature[i]]
                for j, item_data in enumerate(seq_data):
                    actual_len = min(len(item_data), max_array_len)
                    batch_data[i, j, :actual_len] = item_data[:actual_len]
            return torch.from_numpy(batch_data).to(self.dev)
        max_seq_len = max(len(seq_feature[i]) for i in range(batch_size))
        batch_data = np.zeros((batch_size, max_seq_len), dtype=np.int64)
        for i in range(batch_size):
            seq_data = [item[k] for item in seq_feature[i]]
            batch_data[i] = seq_data
        return torch.from_numpy(batch_data).to(self.dev)

    def feat2emb(self, seq, feature_array, mask=None, include_user=False):
        seq = seq.to(self.dev)
        if include_user:
            user_mask = (mask == 2).to(self.dev)
            item_mask = (mask == 1).to(self.dev)
            user_embedding = self.user_emb(user_mask * seq)
            item_embedding = self.item_emb(item_mask * seq)
            item_feat_list = [item_embedding]
            user_feat_list = [user_embedding]
        else:
            item_embedding = self.item_emb(seq)
            item_feat_list = [item_embedding]

        all_feat_types = [
            (self.ITEM_SPARSE_FEAT, 'item_sparse', item_feat_list),
            (self.ITEM_ARRAY_FEAT, 'item_array', item_feat_list),
            (self.ITEM_CONTINUAL_FEAT, 'item_continual', item_feat_list),
        ]
        if include_user:
            all_feat_types.extend([
                (self.USER_SPARSE_FEAT, 'user_sparse', user_feat_list),
                (self.USER_ARRAY_FEAT, 'user_array', user_feat_list),
                (self.USER_CONTINUAL_FEAT, 'user_continual', user_feat_list),
            ])

        for feat_dict, feat_type, feat_list in all_feat_types:
            if not feat_dict:
                continue
            for k in feat_dict:
                tensor_feature = self.feat2tensor(feature_array, k)
                if feat_type.endswith('sparse'):
                    feat_list.append(self.sparse_emb[k](tensor_feature))
                elif feat_type.endswith('array'):
                    feat_list.append(self.sparse_emb[k](tensor_feature).sum(2))
                elif feat_type.endswith('continual'):
                    feat_list.append(tensor_feature.unsqueeze(2))

        for k in self.ITEM_EMB_FEAT:
            batch_size = len(feature_array)
            emb_dim = self.ITEM_EMB_FEAT[k]
            seq_len = len(feature_array[0])
            batch_emb_data = np.zeros((batch_size, seq_len, emb_dim), dtype=np.float32)
            for i, sq in enumerate(feature_array):
                for j, item in enumerate(sq):
                    if k in item:
                        emb_value = item[k]
                        if isinstance(emb_value, np.ndarray) and emb_value.shape[0] == emb_dim:
                            batch_emb_data[i, j] = emb_value
            tensor_feature = torch.from_numpy(batch_emb_data).to(self.dev)
            item_feat_list.append(self.emb_transform[k](tensor_feature))

        all_item_emb = torch.relu(self.itemdnn(torch.cat(item_feat_list, dim=2)))
        if include_user:
            all_user_emb = torch.relu(self.userdnn(torch.cat(user_feat_list, dim=2)))
            return all_item_emb + all_user_emb
        return all_item_emb

    def log2feats(self, log_seqs, mask, seq_feature):
        batch_size = log_seqs.shape[0]
        maxlen = log_seqs.shape[1]
        seqs = self.feat2emb(log_seqs, seq_feature, mask=mask, include_user=True)
        seqs = seqs * (self.item_emb.embedding_dim ** 0.5)
        poss = torch.arange(1, maxlen + 1, device=self.dev).unsqueeze(0).expand(batch_size, -1).clone()
        poss = poss * (log_seqs != 0).long()
        seqs = seqs + self.pos_emb(poss)
        seqs = self.emb_dropout(seqs)

        ones_matrix = torch.ones((maxlen, maxlen), dtype=torch.bool, device=self.dev)
        attention_mask_tril = torch.tril(ones_matrix)
        attention_mask_pad = (mask != 0).to(self.dev)
        attention_mask = attention_mask_tril.unsqueeze(0) & attention_mask_pad.unsqueeze(1)

        for i in range(len(self.attention_layers)):
            if self.norm_first:
                x = self.attention_layernorms[i](seqs)
                mha_outputs, _ = self.attention_layers[i](x, x, x, attn_mask=attention_mask)
                seqs = seqs + mha_outputs
                seqs = seqs + self.forward_layers[i](self.forward_layernorms[i](seqs))
            else:
                mha_outputs, _ = self.attention_layers[i](seqs, seqs, seqs, attn_mask=attention_mask)
                seqs = self.attention_layernorms[i](seqs + mha_outputs)
                seqs = self.forward_layernorms[i](seqs + self.forward_layers[i](seqs))

        return self.last_layernorm(seqs)

    def encode_history(self, hist_ids, hist_types, hist_feats):
        """取末位（最新历史）隐向量，L2 归一化。历史已左填充，末位恒为真实最新的 item。"""
        log_feats = self.log2feats(hist_ids, hist_types, hist_feats)
        return F.normalize(log_feats[:, -1, :], p=2, dim=-1)

    def forward(self, hist_ids, hist_types, hist_feats, target_ids, neg_ids):
        """返回 (seq_emb, pos_emb, neg_emb)，均已 L2 归一化。"""
        seq_emb = self.encode_history(hist_ids, hist_types, hist_feats)
        pos_emb = F.normalize(self.encode_item_ids(target_ids), p=2, dim=-1)
        b, n = neg_ids.shape
        neg_emb = F.normalize(self.encode_item_ids(neg_ids.reshape(-1)).view(b, n, -1), p=2, dim=-1)
        return seq_emb, pos_emb, neg_emb

    def predict(self, log_seqs, seq_feature, mask):
        return F.normalize(self.log2feats(log_seqs, seq_feature, mask)[:, -1, :], p=2, dim=-1)

    @torch.no_grad()
    def encode_all_items(self, item_ids, batch_size=8192):
        outs = []
        for s in range(0, len(item_ids), batch_size):
            chunk = item_ids[s:s + batch_size]
            outs.append(F.normalize(self.encode_item_ids(chunk), p=2, dim=-1))
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def save_item_emb(self, item_ids, retrieval_ids, feat_dict, save_path, batch_size=1024):
        """把候选库 embedding 落盘为 fbin/u64bin（原版依赖，保留以兼容外部工具）。"""
        from pathlib import Path
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        all_embs = []
        for start_idx in tqdm(range(0, len(item_ids), batch_size), desc="Saving item embeddings"):
            end_idx = min(start_idx + batch_size, len(item_ids))
            batch_ids = torch.tensor(list(item_ids[start_idx:end_idx]), device=self.dev)
            all_embs.append(F.normalize(self.encode_item_ids(batch_ids), p=2, dim=-1).cpu().numpy().astype(np.float32))
        final_ids = np.array(retrieval_ids, dtype=np.uint64).reshape(-1, 1)
        final_embs = np.concatenate(all_embs, axis=0)
        save_emb(final_embs, save_path / 'embedding.fbin')
        save_emb(final_ids, save_path / 'id.u64bin')
