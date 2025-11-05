"""
network.py - The core of the neural network
Defines the structure and memory operations
Modifed from STM: https://github.com/seoungwugoh/STM

The trailing number of a variable usually denote the stride
e.g. f16 -> encoded features with stride 16
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from model import cbam
from model.modules import *
import myutils

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        # self.compress = ResBlock(1024, 512)
        self.fusionfeature = FeatureFusionBlock(1024 + 512, 512)
        # self.resblock = ResBlock(512,512)
        self.up_16_8 = UpsampleBlock(512, 512, 256) # 1/16 -> 1/8
        self.up_8_4 = UpsampleBlock(256, 256, 256) # 1/8 -> 1/4
        self.cbam1 = cbam.CBAM(512)
        self.cbam2 = cbam.CBAM(256)
        self.cbam3 = cbam.CBAM(256) 
        self.pred = nn.Conv2d(256, 1, kernel_size=(3,3), padding=(1,1), stride=1)
    def forward(self, x, f8, f4, f16):
        x = self.fusionfeature(x,f16)
        # x = self.fusionfeature(f16,readout)
        x = self.cbam1(x)
        # x = self.resblock(x+r)
        x = self.up_16_8(f8, x)
        x = self.cbam2(x)
        x = self.up_8_4(f4, x)
        x = self.cbam3(x)

        x = self.pred(F.relu(x))
        
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)   # 注意这里只需要上采样2倍
        return x
    
class Decoder_final(nn.Module):
    def __init__(self):
        super().__init__()

        mdim_local = 32
        local_size = 7        
        # Local
        self.local_avg = nn.AvgPool2d(local_size, stride=1, padding=local_size // 2)
        self.local_max = nn.MaxPool2d(local_size, stride=1, padding=local_size // 2)
        self.local_convFM = nn.Conv2d(128, mdim_local, kernel_size=3, padding=1, stride=1)
        self.local_ResMM = ResBlock(mdim_local, mdim_local)
        self.local_pred2 = nn.Conv2d(mdim_local, 1, kernel_size=3, padding=1, stride=1)
        # self.local_pred2 映射到维度1还是维度2呢？ mdim_local, 1（2）
    def forward(self, p, r1):
        #  测试 ：no+1 c h w  # 1 no+1 h w ， 训练： b no+1 h w , b *no+1 c h w
        rough_seg = F.softmax(p, dim=1)  # object-level normalization
        # Local refinement
        bs, obj_n, h, w = rough_seg.shape     # h,w 为H/2,W/2, objn为带背景的目标数
        uncertainty = myutils.calc_uncertainty(rough_seg)
        uncertainty = uncertainty.expand(-1, obj_n, -1, -1).reshape(bs * obj_n, 1, h, w)
        _, _, h, w = r1.shape
        rough_seg = rough_seg.view(bs * obj_n, 1, h, w)  # bs*obj_n, 1, h, w
        r1_weighted = r1 * rough_seg
        r1_local = self.local_avg(r1_weighted)  # bs*obj_n, 64, h, w
        r1_local = r1_local / (self.local_avg(rough_seg) + 1e-8)  # neighborhood reference
        r1_conf = self.local_max(rough_seg)  # bs*obj_n, 1, h, w

        local_match = torch.cat([r1, r1_local], dim=1)
        q = self.local_ResMM(self.local_convFM(local_match))
        q = r1_conf * self.local_pred2(F.relu(q))  # bs * objn 1 h w

        p = p.view(bs * obj_n, -1, h, w)
        p = p + uncertainty * q    # p 为未经过softmax的rough_seg  # q: bs*objn 1 h w
        p = F.interpolate(p, scale_factor=2, mode='bilinear', align_corners=False)  # bs*objn 1 h w
        _, _, new_h, new_w = p.shape
        p = p.view(bs, obj_n, new_h, new_w)  # 最终的mask: b o h w   
        

        return p


class MemoryReader(nn.Module):
    def __init__(self):
        super().__init__()
 
    def get_affinity(self, mk, qk):
        B, CK, T, H, W = mk.shape
        mk = mk.flatten(start_dim=2)
        qk = qk.flatten(start_dim=2)

        # See supplementary material
        a_sq = mk.pow(2).sum(1).unsqueeze(2)
        ab = mk.transpose(1, 2) @ qk

        affinity = (2*ab-a_sq) / math.sqrt(CK)   # B, THW, HW
        
        # softmax operation; aligned the evaluation style
        maxes = torch.max(affinity, dim=1, keepdim=True)[0]
        x_exp = torch.exp(affinity - maxes)
        x_exp_sum = torch.sum(x_exp, dim=1, keepdim=True)
        affinity = x_exp / x_exp_sum 

        return affinity

    def readout(self, affinity, mv):
        B, CV, T, H, W = mv.shape

        mo = mv.view(B, CV, T*H*W) 
        mem = torch.bmm(mo, affinity) # Weighted-sum B, CV, HW
        mem = mem.view(B, CV, H, W)

        # mem_out = torch.cat([mem, qv], dim=1)

        return mem


class STCN(nn.Module):
    def __init__(self, single_object):
        super().__init__()
        self.single_object = single_object

        self.key_encoder = KeyEncoder()
        if single_object:
            self.value_encoder = ValueEncoderSO() 
        else:
            self.value_encoder = ValueEncoder() 

        # Projection from f16 feature space to key space
        self.key_proj = KeyProjection(512, keydim=64)

        # Compress f16 a bit to use in decoding later on
        # self.key_comp = nn.Conv2d(1024, 512, kernel_size=3, padding=1)
        self.key_comp_full = nn.Conv2d(1024, 512, kernel_size=3, padding=1)
        self.ea_att = EA_Block(512,8)
        self.memory = MemoryReader()
        self.decoder = Decoder()
        self.decoder_final = Decoder_final()
    def aggregate(self, prob):
        new_prob = torch.cat([
            torch.prod(1-prob, dim=1, keepdim=True),
            prob
        ], 1).clamp(1e-7, 1-1e-7)
        logits = torch.log((new_prob /(1-new_prob)))
        return logits
    
    def addbg(self, prob):
        new_prob = torch.cat([
            torch.prod(1-prob, dim=1, keepdim=True),
            prob
        ], 1)
        return new_prob

    def encode_key(self, frame): 
        # input: b*t*c*h*w
        b, t = frame.shape[:2]

        f16, f8, f4, r1 = self.key_encoder(frame.flatten(start_dim=0, end_dim=1))
        # k16 = self.key_proj(f16)
        # f16_thin = self.key_comp(f16)  # 
        k16 = self.key_comp_full(f16)
        h,w = k16.shape[-2:]
        # k16.permute(0, 2, 3, 1)  # bt h w c
        k16 = k16.flatten(start_dim=2)  # bt c hw
        k16 = k16.permute(0, 2, 1)  # bt hw c
        full_k_16 = self.ea_att(k16)     #
        full_k_16= full_k_16.permute(0, 2, 1)  # bt c hw
        full_k_16 = full_k_16.view(b*t,-1,h,w)
        full_k_16 = self.key_proj(full_k_16)  # bt c1 h w
        full_k_16 = full_k_16.view(b, t, *full_k_16.shape[-3:]).transpose(1, 2).contiguous()

        # B*C*T*H*W
        # k16 = k16.view(b, t, *k16.shape[-3:]).transpose(1, 2).contiguous()      
        # B*T*C*H*W
        # f16_thin = f16_thin.view(b, t, *f16_thin.shape[-3:])
        f16 = f16.view(b, t, *f16.shape[-3:])
        f8 = f8.view(b, t, *f8.shape[-3:])
        f4 = f4.view(b, t, *f4.shape[-3:])
        r1 = r1.view(b, t, *r1.shape[-3:])
        return full_k_16, f16, f8, f4, r1  # 

    def encode_value(self, frame, kf16, mask, other_mask=None): 
        # Extract memory key/value for a frame
        if self.single_object:
            f16 = self.value_encoder(frame, kf16, mask)
        else:
            f16 = self.value_encoder(frame, kf16, mask, other_mask)
        return f16.unsqueeze(2) # B*512*T*H*W

    def segment(self, qk16, qf16, qf8, qf4, r1, mk16, mv16, selector=None): # qv16 ->qf16
        # q - query, m - memory
        # qv16 is f16_thin above
        affinity = self.memory.get_affinity(mk16, qk16)
        
        if self.single_object:
            logits = self.decoder(self.memory.readout(affinity, mv16), qf8, qf4, qf16)
            prob = torch.sigmoid(logits)
        else:
            logits = torch.cat([
                self.decoder(self.memory.readout(affinity, mv16[:,0]), qf8, qf4, qf16),
                self.decoder(self.memory.readout(affinity, mv16[:,1]), qf8, qf4, qf16),
            ], 1)

            prob = torch.sigmoid(logits)
            prob = prob * selector.unsqueeze(2).unsqueeze(2)

        logits = self.addbg(prob)  # b no+1 h w  此处为 H/2,W/2
        r1_size = r1.shape
        bs, k, _, _ = logits.shape
        r1 = r1.unsqueeze(1).expand(-1, k, -1, -1, -1).reshape(bs * k, *r1_size[1:])
        score = self.decoder_final(logits,r1)   # b no+1 h w 此处为最终加强的 H,W

        _, _, H, W = score.shape
        
        uncertainty = myutils.calc_uncertainty(F.softmax(score, dim=1))
        uncertainty = uncertainty.view(bs, -1).norm(p=2, dim=1) / math.sqrt(H * W)  # [B,1,H,W]
        uncertainty = uncertainty.mean()

        '''
        因为stcn与STM系列不同,在预测掩码的时候一个是直接输出成2维然后取索引1代表当前预测
        一个是直接输出成1维并且是每个目标单独进行并最后连接,所以后续需要进行aggregate生成背景
        并且把他们通过STM的软聚合链接起来,达到同时考虑多目标的目的。
        在这里为了保证最后一次也考虑了多目标，我们再次使用软聚合.
        方式二：或者这里考虑在第一次生成背景像素的时候,要不要使用软聚合
        '''
        score = torch.clamp(score, 1e-7, 1 - 1e-7)
        score = torch.log((score / (1 - score)))       
        prob = F.softmax(score, dim=1)[:, 1:]

        return score, prob, uncertainty

    def forward(self, mode, *args, **kwargs):
        if mode == 'encode_key':
            return self.encode_key(*args, **kwargs)
        elif mode == 'encode_value':
            return self.encode_value(*args, **kwargs)
        elif mode == 'segment':
            return self.segment(*args, **kwargs)
        else:
            raise NotImplementedError


