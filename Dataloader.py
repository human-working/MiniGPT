import tiktoken
import torch
from GPT4StyleTokeniser import GPT4StyleTokenizer   
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader



class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})

        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1: i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]

def create_dataloader_v1(txt, tok, batch_size, max_length, stride,
                         shuffle=True, drop_last=True, num_workers=0):

    dataset = GPTDatasetV1(txt, tok, max_length, stride)

    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, num_workers=num_workers)

    return dataloader



train_ds = load_dataset("roneneldan/TinyStories", split="train[:1%]")
val_ds   = load_dataset("roneneldan/TinyStories", split="validation[:10%]")

train_text = " <|endoftext|> ".join(train_ds["text"])
val_text   = " <|endoftext|> ".join(val_ds["text"])

tok = GPT4StyleTokenizer()
sample = " <|endoftext|>".join(train_ds["text"][:2000]) 

tok.train(sample, vocab_size=1000)
tok.special_tokens["<|endoftext|>"] = len(tok.vocab)      


train_loader = create_dataloader_v1(train_text, tok, batch_size=8, max_length=256, stride=256)
val_loader   = create_dataloader_v1(val_text, tok, batch_size=8, max_length=256, stride=256,
                                    shuffle=False, drop_last=False)

vocab_size = max(max(tok.vocab), *tok.special_tokens.values()) + 1

