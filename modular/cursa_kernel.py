import torch
import torch.nn as nn
import torch.nn.functional as F

class CURSA(nn.Module):

    def __init__(self, landmarks):
        super().__init__()
        self.landmarks = landmarks

    def iterative_inv(self, mat, n_iter = 1):
        W = mat
        U = 1 / torch.max(torch.sum(W, dim = -2)) * W.transpose(-1, -2)
        if W.shape[-1] < W.shape[-2]:
            I = torch.eye(W.shape[-1], device = W.device)
            for _ in range(n_iter):
                UW = U @ W
                temp = -11*I + UW @ (25*I + UW @ (-30*I + UW @ (20*I + UW @ (-7*I + UW))))
                U = -0.25 * temp @ (4*I + UW @ temp) @ U
            for _ in range(n_iter):
                UW = U @ W
                U = 0.25 * (13 * I - UW @ (15 * I - UW @ (7 * I - UW))) @ U
        else:
            I = torch.eye(W.shape[-2], device = W.device)
            for _ in range(n_iter):
                WU = W @ U
                temp = -11*I + WU @ (25*I + WU @ (-30*I + WU @ (20*I + WU @ (-7*I + WU))))
                U = -0.25 * U @ temp @ (4*I + WU @ temp)
            for _ in range(n_iter):
                WU = W @ U
                U = 0.25 * U @ (13 * I - WU @ (15 * I - WU @ (7 * I - WU)))
        return U

    def forward(self, q, k, v, attn_drop_p):
        B1, H1, N, keys_head_dim = q.shape
        segs = N // self.landmarks
        if (N % self.landmarks == 0):
            queries_landmarks = q.reshape(B1, H1, self.landmarks, N // self.landmarks, keys_head_dim).mean(dim = -2)
        else:
            num_k = (segs + 1) * self.landmarks - N
            queries_landmarks_f = q[:, :, :num_k * segs, :].reshape(B1, H1, num_k, segs, keys_head_dim).mean(dim = -2)
            queries_landmarks_l = q[:, :, num_k * segs:, :].reshape(B1, H1, self.landmarks - num_k, segs + 1, keys_head_dim).mean(dim = -2)
            queries_landmarks = torch.cat((queries_landmarks_f, queries_landmarks_l), dim = -2) 
        kernel_1 = torch.nn.functional.softmax(q, dim = -1)
        kernel_2 = torch.nn.functional.softmax(queries_landmarks, dim = -1)
        U = self.iterative_inv(kernel_2)
        v2 = torch.matmul(U, F.scaled_dot_product_attention(queries_landmarks, k, v, dropout_p = attn_drop_p))
        x = kernel_1 @ v2
        return x