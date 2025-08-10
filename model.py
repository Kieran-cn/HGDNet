import os
import time
import glob
import pickle
import random
import argparse
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.nn.utils.rnn import pad_sequence
from torch_geometric.nn import RGCNConv, GraphConv, GCNConv
from itertools import permutations
from module import *
from graph import batch_graphify
from torch_geometric.utils import get_laplacian, to_dense_adj
from torch_geometric.nn import FAConv
from itertools import combinations



class GraphNetwork(torch.nn.Module):
    def __init__(self, num_features, num_relations, time_attn, hidden_size=64, dropout=0.5, no_cuda=False):
        """
        The Speaker-level context encoder in the form of a 2 layer GCN.
        """
        super(GraphNetwork, self).__init__()
        self.no_cuda = no_cuda 
        self.time_attn = time_attn
        self.hidden_size = hidden_size

        ## graph modeling
        self.conv1 = RGCNConv(num_features, hidden_size, num_relations)
        self.conv2 = GraphConv(hidden_size, hidden_size)

        ## nodal attention
        D_h = num_features+hidden_size
        self.grufusion = nn.LSTM(input_size=D_h, hidden_size=D_h, num_layers=2, bidirectional=True, dropout=dropout)

        ## sequence attention
        self.matchatt = MatchingAttention(2*D_h, 2*D_h, att_type='general2')
        self.linear = nn.Linear(2*D_h, D_h)

    def forward(self, features, edge_index, edge_type, seq_lengths, umask):
        '''
        features: input node features: [num_nodes, in_channels]
        edge_index: [2, edge_num]
        edge_type: [edge_num]
        '''

        ## graph model: graph => outputs
        out = self.conv1(features, edge_index, edge_type) # [num_features -> hidden_size]
        out = self.conv2(out, edge_index) # [hidden_size -> hidden_size]
        outputs = torch.cat([features, out], dim=-1) # [num_nodes, num_features(16)+hidden_size(8)]

        ## change utterance to conversation: (outputs->outputs)
        outputs = outputs.reshape(-1, outputs.size(1)) # [num_utterance, dim]
        outputs = utterance_to_conversation(outputs, seq_lengths, umask, self.no_cuda) # [seqlen, batch, dim]
        outputs = outputs.reshape(outputs.size(0), outputs.size(1), 1, -1) # [seqlen, batch, ?, dim]

        ## outputs -> outputs:
        seqlen = outputs.size(0)
        batch = outputs.size(1)
        outputs = torch.reshape(outputs, (seqlen, batch, -1)) # [seqlen, batch, dim]
        outputs = self.grufusion(outputs)[0] # [seqlen, batch, dim]

        ## outputs -> hidden:
        ## sequence attention => [seqlen, batch, d_h]
        if self.time_attn:
            alpha = []
            att_emotions = []
            for t in outputs: # [bacth, dim]
                # att_em: [batch, mem_dim] # alpha_: [batch, 1, seqlen]
                att_em, alpha_ = self.matchatt(outputs, t, mask=umask)
                att_emotions.append(att_em.unsqueeze(0)) # [1, batch, mem_dim]
                alpha.append(alpha_[:,0,:]) # [batch, seqlen]
            att_emotions = torch.cat(att_emotions, dim=0) # [seqlen, batch, mem_dim]
            hidden = F.relu(self.linear(att_emotions)) # [seqlen, batch, D_h]
        else:
            alpha = []
            hidden = F.relu(self.linear(outputs)) # [seqlen, batch, D_h]

        return hidden # [seqlen, batch, D_h]

        
'''
base_model: LSTM or GRU
adim, tdim, vdim: input feature dim
D_e: hidder feature dimensions of base_model is 2*D_e
D_g, D_p, D_h, D_a, graph_hidden_size
'''
class GraphModel(nn.Module):

    def __init__(self, base_model, adim, tdim, vdim, D_e, graph_hidden_size, n_speakers, window_past, window_future,
                 n_classes ,dropout=0.5, time_attn=True, no_cuda=False):
        
        super(GraphModel, self).__init__()

        self.no_cuda = no_cuda
        self.base_model = base_model

        # The base model is the sequential context encoder.
        # Change input features => 2*D_e
        self.lstm = nn.LSTM(input_size=adim+tdim+vdim, hidden_size=D_e, num_layers=2, bidirectional=True, dropout=dropout)
        self.gru = nn.GRU(input_size=adim+tdim+vdim, hidden_size=D_e, num_layers=2, bidirectional=True, dropout=dropout)
       
        ## Defination for graph model
        ## [modality_type=3(AVT); time_order=3(past, now, future)]
        self.n_speakers = n_speakers
        self.window_past = window_past
        self.window_future = window_future
        self.time_attn = time_attn

        ## gain graph models for 'temporal' and 'speaker'
        '''n_relations = 3
        self.graph_net_temporal = GraphNetwork(2*D_e, n_relations, self.time_attn, graph_hidden_size, dropout, self.no_cuda)
        n_relations = n_speakers ** 2
        self.graph_net_speaker = GraphNetwork(2*D_e, n_relations, self.time_attn, graph_hidden_size, dropout, self.no_cuda)'''

        ## classification and reconstruction
        D_h = 2*D_e + graph_hidden_size
        self.smax_fc  = nn.Linear(2*D_e, n_classes)
        self.linear_rec = nn.Linear(2*D_e, adim+tdim+vdim)

        #### modalplex
        self.adim, self.tdim, self.vdim = adim, tdim, vdim
        self.fc1 = nn.Linear(tdim, 2*D_e)      
        self.fc2 = nn.Linear(vdim, 2*D_e)    
        self.fc3 = nn.Linear(adim, 2*D_e)
        self.sdm = StructureDiffusionModuleNew(2*D_e)    
        #self.fc4 = nn.Linear(adim, adim) 
        self.conv1 = GCNConv(2*D_e, 2*D_e)
        self.conv2 = GCNConv(2*D_e, 2*D_e)
        self.conv3 = GCNConv(2*D_e, 2*D_e)
        self.conv4 = GraphDiffusionLayer(2*D_e, 2*D_e)
        # self.conv4 = GCNConv(2*D_e, 2*D_e)
        # self.conv1 = GCNConv(2*D_e, 2*D_e)
        # self.conv2 = GraphDiffusionLayer(2*D_e, 2*D_e)


    def forward(self, inputfeats, qmask, umask, seq_lengths,mask):
        """
        inputfeats -> ?*[seqlen, batch, dim]
        qmask -> [batch, seqlen]
        umask -> [batch, seqlen]
        seq_lengths -> each conversation lens
        """
        #### 
        a = self.fc3(inputfeats[0][:,:,0:self.adim])   #mosi/mosei:[seqlen, batch, 512]
        l = self.fc1(inputfeats[0][:,:,self.adim:self.adim+self.tdim])
        v = self.fc2(inputfeats[0][:,:,self.adim+self.tdim:])

        ## sequence modeling
        ## inputfeats -> outputs [seqlen, batch, ?, dim]
        if self.base_model == 'LSTM':
            outputs, _ = self.lstm(inputfeats[0])  #inputfeats[0]:[seqlen, batch, 2560]
            outputs = outputs.unsqueeze(2)
        elif self.base_model == 'GRU':
            outputs, _ = self.gru(U[0])
            outputs = outputs.unsqueeze(2)
        ## add graph model
        '''features, edge_index, edge_type, edge_type_mapping = batch_graphify(outputs, qmask, seq_lengths, self.n_speakers, 
                                                             self.window_past, self.window_future, 'temporal', self.no_cuda)
        assert len(edge_type_mapping) == 3
        hidden1 = self.graph_net_temporal(features, edge_index, edge_type, seq_lengths, umask)
        features, edge_index, edge_type, edge_type_mapping = batch_graphify(outputs, qmask, seq_lengths, self.n_speakers, 
                                                             self.window_past, self.window_future, 'speaker', self.no_cuda)
        assert len(edge_type_mapping) == self.n_speakers ** 2
        hidden2 = self.graph_net_speaker(features, edge_index, edge_type, seq_lengths, umask)
        hidden = hidden1 + hidden2'''

        #### 
        gnn_edge_index, edge_weight, gnn_features = self.create_gnn_index(a, v, l, outputs.squeeze(2), seq_lengths, mask)
        # x = self.conv4(gnn_features, gnn_edge_index)
        # x = self.conv1(x, gnn_edge_index)
        # x = torch.relu(x)  # 添加激活函数
        # x = self.conv3(x, gnn_edge_index)
        # x = torch.relu(x)  # 添加激活函数
        # # x = self.conv2(x, gnn_edge_index)
        # A = get_dense_adj(gnn_edge_index, gnn_features.size(0))
        # T = 1000
        # t = torch.randint(low=1, high=T, size=(1,)).item()
        # betas = torch.linspace(1e-4, 0.02, T)
        # 将 edge_index 转换为邻接矩阵
        # A = self._edge_index_to_adjacency(edge_index, num_nodes)
        edge_index_hat, structure_loss = self.sdm(gnn_edge_index, gnn_features)

        x = F.relu(self.conv1(gnn_features, gnn_edge_index, edge_weight))
        x = F.relu(self.conv2(x, gnn_edge_index, edge_weight))
        x = F.relu(self.conv3(x, gnn_edge_index, edge_weight))
        x = self.conv4(x, edge_index_hat, edge_weight)
        restored_a, restored_v, restored_l, restored_f = self.reverse(seq_lengths, x)

        hidden = restored_f + restored_a + restored_l + restored_v + outputs.squeeze(2)

        #hidden = outputs.squeeze(2)
        ## for classification
        log_prob = self.smax_fc(hidden) # [seqlen, batch, n_classes]

        ## for reconstruction
        rec_outputs = [self.linear_rec(hidden)]

        return log_prob, rec_outputs, hidden, structure_loss

    # def create_gnn_index(self, a, v, l, f, dia_len, mask):
    #     """
    #     a, v, l: [seq_len, batch, dim]
    #     dia_len: List[int], 对话长度（每个 batch 的有效轮数）
    #     mask: [seq_len, batch, 4]  -> 是否缺失（1 表示存在）
    #     fc1, fc2, fc3: 映射层 (nn.Linear 等)
    #     return: edge_index, features [seq_len, batch, dim]
    #     """
    #     num_modalities = 4
    #     batch_size = len(dia_len)
    #     seq_len = a.size(0)
    #     # 映射各模态特征
    #     f = f  # f: 融合模态，仍是 [seq, batch, dim]
    #     # 特征拼接为 [modality, seq, batch, dim]
    #     mask = torch.cat([mask[0], torch.ones(mask[0].size(0), mask[0].size(1), 1).cuda()], dim=-1)
    #     all_feats = [a, l, v, f]  # list of [seq, batch, dim]
    #     all_feats = [x.permute(1, 0, 2) for x in all_feats]  # -> [batch, seq, dim]
    #     mask = mask.permute(1, 0, 2)  # [batch, seq, 4]
    #     all_edges = []
    #     final_features = []
    #     node_base = 0
    #     node_offset_list = []  # 保存每个 batch 的 node 偏移量
    #     for b in range(batch_size):
    #         cur_len = dia_len[b]
    #         node_offset = node_base
    #         node_offset_list.append(node_offset)
    #         valid_nodes = []
    #         node_map = {}  # (m, t) → node_id
    #         # 节点编号：m * cur_len + t + node_offset
    #         for m in range(num_modalities):
    #             for t in range(cur_len):
    #                 if mask[b, t, m] == 1:
    #                     node_id = node_offset + m * cur_len + t
    #                     node_map[(m, t)] = node_id
    #                     valid_nodes.append(node_id)
    #         # intra-modality edges
    #         for m in range(num_modalities):
    #             nodes_m = [node_map[(m, t)] for t in range(cur_len) if (m, t) in node_map]
    #             all_edges += list(permutations(nodes_m, 2))
    #         # inter-modality edges (同一时间步不同模态)
    #         for t in range(cur_len):
    #             group = [node_map[(m, t)] for m in range(num_modalities) if (m, t) in node_map]
    #             all_edges += list(permutations(group, 2))
    #         # 构造特征：[cur_len * num_modalities, dim]，顺序一致
    #         # 如果缺失模态，则用 0 填充
    #         feat_list = []
    #         for m in range(num_modalities):
    #             for t in range(cur_len):
    #                 if mask[b, t, m] == 1:
    #                     feat = all_feats[m][b, t]
    #                 else:
    #                     feat = torch.zeros_like(all_feats[m][b, 0])
    #                 feat_list.append(feat)
    #         final_features += feat_list
    #         node_base += cur_len * num_modalities  # 为下一个 batch 保留偏移
    #     edge_index = torch.LongTensor(all_edges).T  # [2, num_edges]
    #     features = torch.stack(final_features, dim=0)  # [total_nodes, dim]
    #     return edge_index.cuda(), features.cuda()  # [seq_len, batch, dim']
    

    def create_gnn_index(self, a, v, l, f, dia_len, mask):
        """
        完整可运行的边索引创建函数，生成edge_index和edge_weight
        适用于PyG的GCNConv的forward方法
        
        参数:
            a, v, l, f: 各模态特征 [seq_len, batch, dim]
            dia_len: 每个batch的有效对话长度列表
            mask: [seq_len, batch, 4] 表示各模态在各时间步是否存在
            
        返回:
            edge_index: [2, num_edges] 长整型张量
            edge_weight: [num_edges] 浮点型张量
            features: [total_nodes, dim] 节点特征张量
        """
        # 确保所有特征在正确的设备上
        device = f.device
        
        num_modalities = 4  # a, l, v, f
        batch_size = len(dia_len)
        seq_len = a.size(0)
        
        # 映射各模态特征到 [batch, seq, dim]
        f = f.permute(1, 0, 2)  # [batch, seq, dim]
        mask = torch.cat([mask[0], torch.ones(mask[0].size(0), mask[0].size(1), 1).to(device)], dim=-1)
        mask = mask.permute(1, 0, 2)  # [batch, seq, 4]
        
        all_edges = []
        edge_weights = []
        final_features = []
        node_base = 0
        node_offset_list = []
        
        lambda_t = 0.5  # 时间衰减系数
        
        for b in range(batch_size):
            cur_len = dia_len[b]
            node_offset = node_base
            node_offset_list.append(node_offset)
            node_map = {}  # (m, t) -> node_id
            
            # 1. 创建节点映射: (模态m, 时间t) -> 节点id
            for m in range(num_modalities):
                for t in range(cur_len):
                    if mask[b, t, m] == 1:
                        node_id = node_offset + m * cur_len + t
                        node_map[(m, t)] = node_id
            
            # 2. 构建跨模态边 (同一时间步不同模态节点)
            for t in range(cur_len):
                # 获取当前时间步所有有效模态的节点
                valid_mods = [m for m in range(num_modalities) if (m, t) in node_map]
                if len(valid_mods) >= 2:
                    # 获取这些节点
                    nodes = [node_map[(m, t)] for m in valid_mods]
                    # 获取对应的特征
                    feats = []
                    for m in valid_mods:
                        if m == 0: feats.append(a[t, b])  # 模态a，修正索引顺序
                        elif m == 1: feats.append(l[t, b])  # 模态l，修正索引顺序
                        elif m == 2: feats.append(v[t, b])  # 模态v，修正索引顺序
                        else: feats.append(f[b, t])  # 模态f，注意f已经permute过了
                    
                    # 计算所有节点对
                    for i, j in combinations(range(len(nodes)), 2):
                        # 计算余弦相似度并归一化
                        sim = F.cosine_similarity(feats[i].unsqueeze(0), feats[j].unsqueeze(0), dim=-1)
                        norm_sim = sim / (torch.norm(feats[i]) * torch.norm(feats[j]) + 1e-8)
                        # 应用sigmoid得到权重
                        weight = torch.sigmoid(norm_sim).item()
                        
                        # 添加双向边
                        all_edges.append([nodes[i], nodes[j]])
                        edge_weights.append(weight)
                        all_edges.append([nodes[j], nodes[i]])
                        edge_weights.append(weight)
            
            # 3. 构建模态内边 (同一模态不同时间步节点)
            for m in range(num_modalities):
                # 获取当前模态所有有效时间步
                valid_times = [t for t in range(cur_len) if (m, t) in node_map]
                if len(valid_times) >= 2:
                    # 获取这些时间步的节点
                    nodes = [node_map[(m, t)] for t in valid_times]
                    # 获取对应的特征
                    feats = []
                    times = []
                    for t in valid_times:
                        if m == 0: 
                            feats.append(a[t, b])  # 模态a，修正索引顺序
                            times.append(t)
                        elif m == 1: 
                            feats.append(l[t, b])  # 模态l，修正索引顺序
                            times.append(t)
                        elif m == 2: 
                            feats.append(v[t, b])  # 模态v，修正索引顺序
                            times.append(t)
                        else: 
                            feats.append(f[b, t])  # 模态f，注意f已经permute过了
                            times.append(t)
                    
                    # 计算所有节点对
                    for i, j in combinations(range(len(nodes)), 2):
                        t_i, t_j = times[i], times[j]
                        time_diff = abs(t_i - t_j)
                        time_decay = torch.exp(-torch.tensor(time_diff, dtype=torch.float32)/lambda_t)
                        feat_sim = F.cosine_similarity(feats[i].unsqueeze(0), feats[j].unsqueeze(0), dim=-1)
                        weight = F.relu(feat_sim + lambda_t * time_decay).item()
                        
                        # 添加双向边
                        all_edges.append([nodes[i], nodes[j]])
                        edge_weights.append(weight)
                        all_edges.append([nodes[j], nodes[i]])
                        edge_weights.append(weight)
            
            # 4. 构造节点特征
            feat_list = []
            for m in range(num_modalities):
                for t in range(cur_len):
                    if mask[b, t, m] == 1:
                        if m == 0: feat = a[t, b]  # 模态a，修正索引顺序
                        elif m == 1: feat = l[t, b]  # 模态l，修正索引顺序
                        elif m == 2: feat = v[t, b]  # 模态v，修正索引顺序
                        else: feat = f[b, t]  # 模态f，注意f已经permute过了
                    else:
                        if m == 0: feat = torch.zeros_like(a[0, b])  # 模态a，修正索引顺序
                        elif m == 1: feat = torch.zeros_like(l[0, b])  # 模态l，修正索引顺序
                        elif m == 2: feat = torch.zeros_like(v[0, b])  # 模态v，修正索引顺序
                        else: feat = torch.zeros_like(f[b, 0])  # 模态f，注意f已经permute过了
                    feat_list.append(feat)
            final_features += feat_list
            
            node_base += cur_len * num_modalities
        
        # 转换为张量
        edge_index = torch.LongTensor(all_edges).t().to(device)  # [2, num_edges]
        edge_weight = torch.FloatTensor(edge_weights).to(device)  # [num_edges]
        features = torch.stack(final_features, dim=0).to(device)  # [total_nodes, dim]
        
        return edge_index, edge_weight, features


    def reverse(self, dia_len, features):
        # 重新reshape回 [seq_len, batch, dim] 的结构
        ls=[]
        ai=[]
        vs=[]
        fs=[]
        for i in dia_len:
            aa = features[0:1*i]
            ll = features[1*i:2*i]
            vv = features[2*i:3*i]
            ff = features[3*i:4*i]
            features = features[4*i:]
            ls.append(ll)
            ai.append(aa)
            vs.append(vv)
            fs.append(ff)
        padded_l = self.pad_tensors_to_max_size(ls)
        padded_a = self.pad_tensors_to_max_size(ai)
        padded_v = self.pad_tensors_to_max_size(vs)
        padded_f = self.pad_tensors_to_max_size(fs)
        restored_l = torch.cat([t.unsqueeze(1) for t in padded_l],dim=1)
        restored_a = torch.cat([t.unsqueeze(1) for t in padded_a],dim=1)
        restored_v = torch.cat([t.unsqueeze(1) for t in padded_v],dim=1)
        restored_f = torch.cat([t.unsqueeze(1) for t in padded_f],dim=1)
        #features = torch.cat([tmpl, tmpa, tmpv], dim=-1)
        return restored_a, restored_v, restored_l, restored_f

    def pad_tensors_to_max_size(self, tensors):
        # 计算所有 tensor 在 dim=0 方向上的最大尺寸
        max_size_0 = max(t.size(0) for t in tensors)
        padded_tensors = []
        for tensor in tensors:
            # 计算每个 tensor 在 dim=0 上需要填充的大小
            padding_size = max_size_0 - tensor.size(0)
            # 对 tensor 在 dim=0 方向上进行填充
            if padding_size > 0:
                # 填充：pad=(0, 0, 0, padding_size)，表示在 dim=0 方向填充
                tensor_padded = F.pad(tensor, (0, 0, 0, padding_size))
            else:
                # 如果不需要填充，直接使用原 tensor
                tensor_padded = tensor
            padded_tensors.append(tensor_padded)
        return padded_tensors
    

    
class GraphDiffusionLayer(nn.Module):
    def __init__(self, in_features, out_features,  diffusion_steps=5, alpha=0.1):
        """
        A simple Graph Diffusion Layer that applies diffusion over the graph.
        - in_features: Input node feature dimension
        - out_features: Output node feature dimension
        - num_relations: (Optional) Number of relations for multi-relational graphs
        - diffusion_steps: Number of diffusion steps
        - alpha: Diffusion coefficient
        """
        super(GraphDiffusionLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.diffusion_steps = diffusion_steps
        self.alpha = alpha

        # Learnable transformation after diffusion
        self.weight = nn.Parameter(torch.Tensor(in_features, out_features))
        self.reset_parameters()

    def reset_parameters(self):
        # Xavier initialization for the weights
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x, edge_index, edge_weight):
        """
        x: Node features [num_nodes, in_features]
        edge_index: Edge index [2, num_edges]
        """
        # Get the adjacency matrix (sparse) and normalize it
        num_nodes = x.size(0)
        edge_index, edge_weight = get_laplacian(edge_index , normalization='sym')
        adj_matrix = to_dense_adj(edge_index, edge_attr=edge_weight, max_num_nodes=num_nodes).squeeze(0)

        # Apply diffusion for a given number of steps
        x_diffused = x
        for _ in range(self.diffusion_steps):
            x_diffused = self.alpha * torch.matmul(adj_matrix, x_diffused) + (1 - self.alpha) * x

        # Apply learnable transformation
        out = torch.matmul(x_diffused, self.weight)
        return out
    
class DiffusionModel(nn.Module):
    def __init__(self, item_size, T, gamma_min, gamma_max, s, model):
        super(DiffusionModel, self).__init__()
        self.item_size = item_size
        self.T = T
        self.gamma_min = gamma_min
        self.gamma_max = gamma_max
        self.s = s
        self.model = model  # 用于去噪的神经网络

    def beta_t(self, t):
        """Calculate beta at step t."""
        # 防止 beta_t 变得过小，可以适当增加 gamma_min 或限制 s 的影响
        beta = (self.gamma_min + (t - 1) / (self.T - 1) * (self.gamma_max - self.gamma_min)) * 1
        beta = torch.tensor(beta)
        return beta

    def bar_gamma_t(self, t):
        """Calculate cumulative product of gamma up to step t."""
        bar_gamma = 1
        for t_prime in range(1, t + 1):
            # 将每一步的 beta_t 限制为最小值，避免 bar_gamma_t 过小
            bar_gamma *= 1 - self.beta_t(t_prime)
            # 防止 bar_gamma_t 在逐步累积时变得过小
        return bar_gamma

    def forward_diffusion(self, a_u):
        """Forward diffusion process."""
        batch_size = a_u.shape[0]
        alpha_t = torch.zeros(batch_size, self.item_size, self.T).to(a_u.device)
        
        alpha_0 = a_u  # Initial state

        for t in range(1, self.T + 1):
            gamma_t = 1 - self.beta_t(t)
            bar_gamma_t = self.bar_gamma_t(t)

            # Reparameterization trick
            epsilon = torch.randn_like(alpha_0)

            alpha_t[:, :, t - 1] = torch.sqrt(bar_gamma_t) * alpha_0 + torch.sqrt(1 - bar_gamma_t) * epsilon
        return alpha_t

    def reverse_diffusion(self, alpha_T):
        """Reverse diffusion process."""
        batch_size = alpha_T.shape[0]
        alpha_t = alpha_T  # Start from noise (alpha_T)

        for t in range(self.T, 0, -1):
            # Predict the mean and variance for step t-1 from the model
            epsilon_theta = alpha_t  # Neural network prediction of noise

            bar_gamma_t = self.bar_gamma_t(t)

            # Calculate the mean (mu_{t-1}) and variance (sigma_{t-1}^2)
            mu_t_minus_1 = (alpha_t - torch.sqrt(1 - bar_gamma_t) * epsilon_theta) / torch.sqrt(bar_gamma_t)
            # Ensure that variance does not get too small
            sigma_t_minus_1 = torch.sqrt(self.beta_t(t))  # Assuming constant variance

            # Sample from the distribution q(alpha_{t-1} | alpha_t)
            if t > 1:
                epsilon_t_minus_1 = torch.randn_like(alpha_t)  # Sample noise
                alpha_t = mu_t_minus_1 + sigma_t_minus_1 * epsilon_t_minus_1
            else:
                alpha_t = mu_t_minus_1  # No noise at t=0

        return alpha_t  # Final output is a generated sample

class DenoiseWithDiffusion(nn.Module):
    def __init__(self, in_dims, out_dims, emb_size, norm='batch'):
        """
        Denoising method as part of DiffMM model to clean up noisy diffusion results.
        - in_dims: Input feature dimensions (can be a list of dimensions for different modalities)
        - out_dims: Output feature dimensions
        - emb_size: Embedding size for each node or item
        - norm: Normalization method, either 'batch' or 'layer'
        """
        super(DenoiseWithDiffusion, self).__init__()
        self.denoiser = SimpleDenoiser(in_dims[0], 64)
        self.diffusion_model = DiffusionModel(item_size=in_dims[0], T=5, gamma_min=0.001, gamma_max=0.02, s=0.5, model=self.denoiser)

    def forward(self, x):
        alpha_t = self.diffusion_model. forward_diffusion(x)

        generated_samples = self.diffusion_model.reverse_diffusion(alpha_t[:, :, -1])  # 使用最后一个时间步的噪声进行反向生成

        return generated_samples


    
class GraphDiffusionWithDenoise(nn.Module):
    def __init__(self, in_features, out_features, diffusion_steps=5, alpha=0.1, emb_size=64, norm='batch'):
        """
        Graph Diffusion Layer with Denoising.
        - in_features: Input feature dimension
        - out_features: Output feature dimension
        - diffusion_steps: Number of diffusion steps
        - alpha: Diffusion coefficient
        - emb_size: Size of the embedding for denoising
        - norm: Normalization method, either 'batch' or 'layer'
        """
        super(GraphDiffusionWithDenoise, self).__init__()
        self.diffusion_layer = GraphDiffusionLayer(in_features, out_features, diffusion_steps, alpha)
        self.denoise_layer = DenoiseWithDiffusion([out_features], [out_features], emb_size, 1000)

    def forward(self, x, edge_index):
        """
        Forward pass through the diffusion and denoise layers.
        x: Node features [num_nodes, in_features]
        edge_index: Edge index [2, num_edges]
        """
        # Diffuse the features using the diffusion layer
        diffused_features = self.diffusion_layer(x, edge_index)

        # Denoise the diffused features
        denoised_features = self.denoise_layer(diffused_features)

        return denoised_features
    
class SimpleDenoiser(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(SimpleDenoiser, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, input_size)

    def forward(self, x, t):
        """Simple feedforward neural network for denoising."""
        x = F.relu(self.fc1(x))
        return self.fc2(x)

# class StructureVESDE:
#     def __init__(self, sigma_min=0.01, sigma_max=50.0, N=20):
#         self.sigma_min = sigma_min
#         self.sigma_max = sigma_max
#         self.N = N
#         self.sigmas = torch.exp(torch.linspace(
#             torch.log(torch.tensor(sigma_min)),
#             torch.log(torch.tensor(sigma_max)),
#             N
#         ))

#     def marginal_std(self, t):  # continuous σ(t)
#         return self.sigma_min * (self.sigma_max / self.sigma_min) ** t

#     def add_noise(self, A0, t):
#         sigma_t = self.marginal_std(t).view(-1, 1, 1)
#         noise = torch.randn_like(A0)
#         A_t = A0 + sigma_t * noise
#         return A_t, noise, sigma_t
    
# class StructureScoreNet(nn.Module):
#     def __init__(self, node_feat_dim, hidden_dim=128):
#         super().__init__()
#         self.node_feat_dim = node_feat_dim

#         input_dim = node_feat_dim * 2 + 1  # node_i, node_j, t
#         self.mlp = nn.Sequential(
#             nn.Linear(input_dim, hidden_dim),
#             nn.ReLU(),
#             nn.Linear(hidden_dim, 1)
#         )

#     def forward(self, A_t, t, x):
#         """
#         A_t: (N, N)
#         t: scalar tensor
#         x: (N, node_feat_dim)
#         """
#         N = A_t.size(0)
#         device = A_t.device

#         i_idx, j_idx = torch.meshgrid(
#             torch.arange(N, device='cuda'),
#             torch.arange(N, device='cuda'),
#             indexing='ij'
#         )

#         x_i = x[i_idx.reshape(-1)]  # (N², dim)
#         x_j = x[j_idx.reshape(-1)]  # (N², dim)
#         t_embed = t.expand(N * N, 1)  # (N², 1)

#         input_feat = torch.cat([x_i, x_j, t_embed], dim=1)  # (N², 2*dim + 1)
#         score_flat = self.mlp(input_feat).view(N, N)  # (N, N)
#         return score_flat
    
# class StructureSampler:
#     def __init__(self, sde: StructureVESDE, score_model, N=20):
#         self.sde = sde
#         self.score_model = score_model
#         self.N = N

#     def sample(self, shape):
#         dt = torch.tensor(1.0 / self.N, device='cuda')
#         A_t = torch.randn(shape).to('cuda') * self.sde.sigma_max
#         for i in reversed(range(self.N)):
#             t = torch.tensor(i / self.N, device=A_t.device)
#             sigma = self.sde.marginal_std(t)
#             score = self.score_model(A_t, t)
#             A_t = A_t + sigma ** 2 * score * dt + torch.randn_like(A_t) * torch.sqrt(dt) * sigma
#         return A_t
    
# class StructureDiffusionModule(nn.Module):
#     def __init__(self, node_feat_dim, hidden_dim=128, T=20):
#         super().__init__()
#         self.sde = StructureVESDE(N=T)
#         self.score_model = StructureScoreNet(node_feat_dim, hidden_dim=hidden_dim)
#         self.T = T

#     def forward(self, edge_index, x):
#         num_nodes = x.size(0)
#         A0 = edge_index_to_dense_adj(edge_index, num_nodes)

#         t = torch.rand(1, device=x.device)
#         A_t, noise, sigma_t = self.sde.add_noise(A0, t)

#         score = self.score_model(A_t, t, x)
#         loss = ((score * sigma_t - noise) ** 2).mean()

#         with torch.no_grad():
#             sampler = StructureSampler(self.sde, lambda A_t, t_: self.score_model(A_t, t_, x), N=self.T)
#             A_hat = sampler.sample(A0.shape)

#         edge_index_hat = (A_hat > 0.5).nonzero(as_tuple=False).T
#         return edge_index_hat, loss
    
# def edge_index_to_dense_adj(edge_index, num_nodes):
#     A = torch.zeros(num_nodes, num_nodes, device=edge_index.device)
#     A[edge_index[0], edge_index[1]] = 1.0
#     return A

class VPSDE:
    def __init__(self, beta_min=0.1, beta_max=20.0):
        self.beta_min = beta_min
        self.beta_max = beta_max

    def marginal_sigma(self, t):
        return torch.sqrt(1. - torch.exp(-2 * (self.beta_min + 0.5 * (self.beta_max - self.beta_min) * t) * t))

    def add_noise(self, A0, t):
        sigma = self.marginal_sigma(t)
        noise = torch.randn_like(A0)
        A_t = A0 + sigma * noise
        return A_t, noise, sigma

class StructureScoreNet(nn.Module):
    def __init__(self, node_feat_dim, hidden_dim=128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(node_feat_dim * 2 + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, edge_index_pairs, t, x):
        x_i = x[edge_index_pairs[:, 0]]
        x_j = x[edge_index_pairs[:, 1]]
        t_embed = t.expand(edge_index_pairs.size(0), 1)
        input_feat = torch.cat([x_i, x_j, t_embed], dim=1)
        score = self.mlp(input_feat).squeeze(-1)
        return score

def edge_index_to_dense_adj(edge_index, max_num_nodes):
    adj = to_dense_adj(edge_index=edge_index, max_num_nodes=max_num_nodes)
    return adj  # shape: (1, N, N)

class StructureDiffusionModuleNew(nn.Module):
    def __init__(self, node_feat_dim):
        super().__init__()
        self.sde = VPSDE()
        self.score_model = StructureScoreNet(node_feat_dim)

    def forward(self, edge_index, x):
        num_nodes = x.size(0)
        A0 = edge_index_to_dense_adj(edge_index, max_num_nodes=num_nodes).squeeze(0)

        # 正样本边
        row, col = edge_index
        positive_edges = torch.stack([row, col], dim=1)

        # 负样本边（简单随机负采样）
        neg_row = torch.randint(0, num_nodes, (row.size(0),), device=x.device)
        neg_col = torch.randint(0, num_nodes, (col.size(0),), device=x.device)
        negative_edges = torch.stack([neg_row, neg_col], dim=1)

        all_edges = torch.cat([positive_edges, negative_edges], dim=0)  # shape: (2E, 2)

        # 添加噪声
        t = torch.rand(1, device=x.device)
        A_t, noise, sigma_t = self.sde.add_noise(A0, t)

        A_t_edge = A_t[all_edges[:, 0], all_edges[:, 1]]
        noise_edge = noise[all_edges[:, 0], all_edges[:, 1]]
        sigma_edge = sigma_t.view(1)

        score_pred = self.score_model(all_edges, t, x)
        loss = ((score_pred * sigma_edge - noise_edge) ** 2).mean()

        # 构造更新后的边
        with torch.no_grad():
            score_all = self.score_model(all_edges, t, x).sigmoid()
            new_adj = torch.zeros_like(A0)
            new_adj[all_edges[:, 0], all_edges[:, 1]] = score_all
            edge_index_hat = (new_adj > 0.5).nonzero(as_tuple=False).T  # shape: (2, E_new)

        return edge_index_hat, loss
