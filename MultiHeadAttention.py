import torch.nn as nn
import torch 

""" 

Multi-head self-attention

1. Each token vector is multiplied by three learned matrices (W_query, W_key,
   W_value) to make its query, key and value vectors.

2. Attention scores: each token's query is dot-producted with every token's key.
   This gives one row of scores per token: how relevant each other token is to it.

3. The scores are scaled by sqrt(d_k), future positions are masked (causal),
   and softmax turns each row into attention weights that sum to 1.

4. Context vector: the weighted sum of the value vectors, using that token's
   attention weights as the multipliers.

5. Multi-head: each head has its own W_query, W_key and W_value, so it learns a
   different kind of relationship and produces its own context vectors. The
   heads' outputs are concatenated and passed through W_out to give each token's
   final context vector. Stacked for all tokens, these form the context matrix.

6. To ensure the model only predicts future tokens in the semantic flow, we use a 
    mask that sets all scores where j > i to -inf before softmax (so their weight becomes 0),
    where j refers to the column and i refers to the token row

7. A drop out matrix is applied that randomly zeroes some attention weights during
    training. This prevents overfitting in the training 
    process
   
"""
class MultiHeadAttention(nn.Module):
    def __init__(self, dimension_i, dimension_out, num_heads, dropout, context_length, qkv_bias):
        super().__init__() 
        assert dimension_out % num_heads == 0, "dimension_out must be divisible by num_heads"

        self.num_heads = num_heads                     
        self.head_dim = dimension_out // num_heads    
        self.dimension_out = dimension_out

        self.W_query = nn.Linear(dimension_i, dimension_out, bias=qkv_bias)
        self.W_key   = nn.Linear(dimension_i, dimension_out, bias=qkv_bias)   
        self.W_value = nn.Linear(dimension_i, dimension_out, bias=qkv_bias)
        self.out_proj = nn.Linear(dimension_out, dimension_out) 
        self.dropout = nn.Dropout(dropout)
        self.register_buffer('mask', torch.triu(torch.ones(context_length, context_length), diagonal=1))



    def forward(self, tokenvec):  

        #dictionary of batchsize, numoftokens, dimenensions of the input 

        b, num_tokens, dimension_i = tokenvec.shape

        keys    = self.W_key(tokenvec)
        values  = self.W_value(tokenvec)
        queries = self.W_query(tokenvec)

        # split into heads, then transpose to (b, num_heads, num_tokens, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)       
        values = values.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        attentionscores = queries @ keys.transpose(2, 3) 

        mask = self.mask.bool()[:num_tokens, :num_tokens] #diagnol, from where j <= i 

        
        attentionscores.masked_fill_(mask, -torch.inf)

        attentionweight = torch.softmax(attentionscores / keys.shape[-1]**0.5, dim=-1)

        attentionweight = self.dropout(attentionweight)

        contextvector = (attentionweight @ values).transpose(1, 2) 
   
        contextvector = contextvector.contiguous().view(b, num_tokens, self.dimension_out)
        contextvector = self.out_proj(contextvector)

        return contextvector