from collections import Counter, deque
from functools import lru_cache
import re

'''
To ensure I understood how modern GPT models handle tokenisation, I built a GPT-4 style tokeniser by scratch

This useses the following:

1. Pre-Tokenise using a Regex that splits text into 3 byte chunks

2. BPE algorithm by "A New Algorithm for Data Compression" by Philip Gage

3. The use of <|endoftext|> placeholders 

#

'''


GPT4_SPLIT = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

class GPT4StyleTokenizer:
    def __init__(self):
        
        self.merges = {}  
        self.vocab = {i: bytes([i]) for i in range(256)}   #
        self.special_tokens = {}  


    def makepairs(ids):
        return [(ids[i], ids[i + 1]) for i in range(len(ids) - 1)]

    def merge(chunks):
        return 
    
    def train(self, text, vocab_size, allowed_special={"<|endoftext|>"}):
  
        chunks = re.findall(GPT4_SPLIT, text)
        ids_per_chunk = []
      
        for chunk in chunks:
                ids = list(chunk.encode("utf-8"))
                ids_per_chunk.append(ids)
        for chunk, ids in zip(chunks, ids_per_chunk):
            print(chunk, ids)              
            pairs = self.makepairs(ids)

        num_merges = vocab_size - 256
        for k in range(num_merges):

            counts = {}
            for pair in pairs:
                counts[pair] = counts.get(pair, 0) + 1

            best = max(counts, key=counts.get)
            new_id = 256 + k
            

   

    
