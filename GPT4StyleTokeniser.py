
from functools import lru_cache
import regex as re  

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
        self.vocab = {i: bytes([i]) for i in range(256)}   
        self.special_tokens = {}  
        self._encode_chunk_cached = lru_cache(maxsize=10_000)(self._encode_chunk)
    
    def makepairs(self, ids):
        return list(zip(ids, ids[1:])) 

    def merge(self, ids, pair, new_id):
        new_ids = []
        i = 0
        while i < len(ids):
           
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                new_ids.append(new_id)  
                i += 2                  
            else:
                new_ids.append(ids[i])   
                i += 1                
        return new_ids
    
    def train(self, text, vocab_size, allowed_special="<|endoftext|>"):

        self._encode_chunk_cached.cache_clear()

        '''
            To ensure we do not train and add the specialtext to our learned
            vocab in the 1000 slots we are using for our tokeniser
        '''
        pattern = "(" + "|".join(re.escape(t) for t in ["<|endoftext|>"]) + ")"
        pieces = [p for p in re.split(pattern, text) if p != "<|endoftext|>"]
        chunks = [c for p in pieces for c in re.findall(GPT4_SPLIT, p)]

        chunks = re.findall(GPT4_SPLIT, text) 

        ids_per_chunk = [list(chunk.encode("utf-8")) for chunk in chunks]

        num_merges = vocab_size - 256

        self.special_tokens = {"<|endoftext|>": vocab_size}
        self.vocab[vocab_size] = "<|endoftext|>".encode("utf-8")
        

        for k in range(num_merges):
         
            counts = {}
            for ids in ids_per_chunk:
                for pair in self.makepairs(ids):
                    counts[pair] = counts.get(pair, 0) + 1

            if not counts:          
                break

         
            best = max(counts, key=counts.get)
            new_id = 256 + k

           
            ids_per_chunk = [self.merge(ids, best, new_id) for ids in ids_per_chunk]

          
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
                

    def encode_ordinary(self, text):
        ids = []
       
        for chunk in re.findall(GPT4_SPLIT, text):
        
            ids.extend(self._encode_chunk_cached(chunk))

        return ids


    def encode(self, text, allowed_special=frozenset()):
        if not self.special_tokens:
            return self.encode_ordinary(text)

        pattern = "(" + "|".join(re.escape(t) for t in self.special_tokens) + ")"
        parts = re.split(pattern, text)

        ids = []
        for piece in parts:
            if piece in self.special_tokens and piece in allowed_special:
                ids.append(self.special_tokens[piece])
            elif piece in self.special_tokens:
                raise ValueError(f"special token {piece!r} found in text but not in allowed_special")
            else:
                ids.extend(self.encode_ordinary(piece))
        return ids




    def decode(self, ids):
        
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")