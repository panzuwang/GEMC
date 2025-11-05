"""
eval_network.py - Evaluation version of the network
The logic is basically the same
but with top-k and some implementation optimization

The trailing number of a variable usually denote the stride
e.g. f16 -> encoded features with stride 16
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.modules import *
from model.network import Decoder, Decoder_final
from model.aggregate import aggregate

class STCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.key_encoder = KeyEncoder() 
        self.value_encoder = ValueEncoder() 

        # Projection from f16 feature space to key space
        self.key_proj = KeyProjection(512, keydim=64)

        # Compress f16 a bit to use in decoding later on
        # self.key_comp = nn.Conv2d(1024, 512, kernel_size=3, padding=1)
        self.key_comp_full = nn.Conv2d(1024, 512, kernel_size=3, padding=1)
        self.ea_att = EA_Block(512,8)    
        self.decoder = Decoder()
        self.decoder_final = Decoder_final()
    def encode_value(self, frame, kf16, masks): 
        k, _, h, w = masks.shape  # 这里k为number_obj

        # Extract memory key/value for a frame with multiple masks
        frame = frame.view(1, 3, h, w).repeat(k, 1, 1, 1)
        # Compute the "others" mask
        if k != 1:
            others = torch.cat([
                torch.sum(
                    masks[[j for j in range(k) if i!=j]]
                , dim=0, keepdim=True)
            for i in range(k)], 0)
        else:
            others = torch.zeros_like(masks)

        f16 = self.value_encoder(frame, kf16.repeat(k,1,1,1), masks, others)

        return f16.unsqueeze(2)
    
    def addbg(self, prob):
        new_prob = torch.cat([
            torch.prod(1-prob, dim=0, keepdim=True),
            prob
        ], 0)
        return new_prob
    
    def encode_key(self, frame):
        f16, f8, f4, r1 = self.key_encoder(frame)
        # k16 = self.key_proj(f16)
        k16 = self.key_comp_full(f16)
        b,c,h,w = k16.shape
        # k16.permute(0, 2, 3, 1)  # b h w c
        k16 = k16.flatten(start_dim=2)  # b c hw
        k16 = k16.permute(0, 2, 1)  # b hw c        
        full_k_16 = self.ea_att(k16)
        full_k_16 = full_k_16.permute(0, 2, 1)  # b c hw
        full_k_16 = full_k_16.view(b,c,h,w)
        full_k_16 = self.key_proj(full_k_16)       
        # f16_thin = self.key_comp(f16)

        return full_k_16, f16, f8, f4, r1 # 

    def segment_with_query(self, mem_bank, qf8, qf4, r1, qk16, qf16): 
        k = mem_bank.num_objects
        # r1 : 1 c h w
        readout_mem = mem_bank.match_memory(qk16)  # no, CV, h, w
        # qv16 = qv16.expand(k, -1, -1, -1)          # no CV h w
        # qv16 = torch.cat([readout_mem, qv16], 1)   # no 1028 h w
        qf16 = qf16.expand(k, -1, -1, -1)
        out = torch.sigmoid(self.decoder(readout_mem, qf8, qf4, qf16))   # no 1 h w : ->  no 1 H/2, W/2
        sough_seg = self.addbg(out)  # no+1 1 h w  此处为 H/2,W/2
        sough_seg = sough_seg.permute(1,0,2,3)  # 1 no+1 h w
        r1 = r1.expand(sough_seg.shape[1], -1, -1, -1)  # no+1 c h w  # 1 no+1 h w
        score = self.decoder_final(sough_seg,r1)  # 1 NO+1 H W 最终的分割目标
        score = torch.clamp(score, 1e-7, 1 - 1e-7)
        score = torch.log((score / (1 - score)))   # 最后在进行一下软聚合操作
        score = score.permute(1,0,2,3)
        return score

    def segment_with_query_youtube(self, mem_bank, qf8, qf4, qk16, qf16): 
        k = mem_bank.num_objects
        # r1 : 1 c h w
        readout_mem = mem_bank.match_memory(qk16)  # no, CV, h, w
        # qv16 = qv16.expand(k, -1, -1, -1)          # no CV h w
        # qv16 = torch.cat([readout_mem, qv16], 1)   # no 1028 h w
        qf16 = qf16.expand(k, -1, -1, -1)
        out = torch.sigmoid(self.decoder(readout_mem, qf8, qf4, qf16))   # no 1 h w : ->  no 1 H/2, W/2
        return out  

    def segment_final(self,out_mask,r1):
        sough_seg = self.addbg(out_mask)  # no+1 1 h w  此处为 H/2,W/2
        sough_seg = sough_seg.permute(1,0,2,3)  # 1 no+1 h w
        # r1 : 1 c h w
        r1 = r1.expand(sough_seg.shape[1], -1, -1, -1)  # no+1 c h w  # 1 no+1 h w
        score = self.decoder_final(sough_seg,r1)  # 1 NO+1 H W 最终的分割目标
        score = torch.clamp(score, 1e-7, 1 - 1e-7)
        score = torch.log((score / (1 - score)))   # 最后在进行一下软聚合操作
        score = score.permute(1,0,2,3)
        return score