import torch
from torch.utils.data import Dataset
from dataclasses import dataclass
import csv
from collections import Counter
import torch.nn as nn
import numpy as np
from torch.nn.utils.rnn import pad_sequence
import os
from torch.utils.data import DataLoader


TRAIN_PATH = 'train.csv'
VALID_PATH = 'valid.csv'
TEST_PATH = 'test.csv'
EMBEDDING_PATH = 'vector_representation.txt'

@dataclass
class Instance:
    sentence: str
    sentiment: str

class NLPDataset(Dataset):
    def __init__(self, csv_file_path, text_vocab, label_vocab, tokenizer=str.split):
        self.instances = []
        self.text_vocab = text_vocab
        self.label_vocab = label_vocab
        self.tokenizer = tokenizer

        with open(csv_file_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                *sentence_parts, sentiment = row
                sentence = ','.join(sentence_parts).strip()
                sentiment = sentiment.strip().lower()
                self.instances.append(Instance(sentence=sentence, sentiment=sentiment))

    def __len__(self):
        return len(self.instances)

    def __getitem__(self, idx):
        instance = self.instances[idx]
        tokens = self.tokenizer(instance.sentence)

        numericalized_text = self.text_vocab.encode(tokens)

        label_str = instance.sentiment
        labels = [lab for lab in self.label_vocab.itos if lab not in ("<PAD>", "<UNK>")]
        if len(labels) == 2:
            binary_label_map = {labels[0]: 0.0, labels[1]: 1.0}
        else:
            binary_label_map = {lab: float(i) for i, lab in enumerate(labels)}

        binary_label = binary_label_map.get(label_str, 0.0)
        numericalized_label = torch.tensor(binary_label, dtype=torch.float)

        return numericalized_text, numericalized_label

    def get_all_sentences(self):
        return [instance.sentence for instance in self.instances]

    def get_all_labels(self):
        return [self.label_map[instance.sentiment] for instance in self.instances]

    def get_instance(self, idx):
        return self.instances[idx]




class Vocab:
    def __init__(self, counter: Counter, max_size=-1, min_freq=1):
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"

        
        self.itos = [self.pad_token, self.unk_token]  
        self.stoi = {self.pad_token: 0, self.unk_token: 1} 

        
        tokens_and_freqs = [
            (tok, freq) for tok, freq in counter.items() if freq >= min_freq
        ]

    
        tokens_and_freqs.sort(key=lambda x: (-x[1], x[0]))

        if max_size != -1:
            tokens_and_freqs = tokens_and_freqs[: max_size - len(self.itos)]

        for tok, _ in tokens_and_freqs:
            self.stoi[tok] = len(self.itos)
            self.itos.append(tok)

    def encode(self, item):
        
        if isinstance(item, str):  
            return torch.tensor(self.stoi.get(item, self.stoi[self.unk_token]))
        elif isinstance(item, list):  
            return torch.tensor(
                [self.stoi.get(tok, self.stoi[self.unk_token]) for tok in item],
                dtype=torch.long
            )
        else:
            raise TypeError("Input to encode must be a string or list of strings")

    def __len__(self):
        return len(self.itos)



def build_embedding_matrix(vocab, embedding_dim=300, 
                           embedding_path=None, 
                           init_type="normal"):

    vocab_size = len(vocab.itos)

    
    embedding_matrix = torch.randn(vocab_size, embedding_dim)

    embedding_matrix[0] = torch.zeros(embedding_dim)

    pretrained_loaded = set()

    if init_type == "pretrained" and embedding_path:
        with open(embedding_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) < embedding_dim + 1:
                    continue  
                word = parts[0]
                try:
                    vector = torch.tensor([float(x) for x in parts[1:]], dtype=torch.float)
                except ValueError:
                    continue  

                if word in vocab.stoi:
                    idx = vocab.stoi[word]
                    embedding_matrix[idx] = vector
                    pretrained_loaded.add(word)

        freeze = True
    else:
        freeze = False  

    embedding_layer = nn.Embedding.from_pretrained(
        embeddings=embedding_matrix,
        freeze=freeze,
        padding_idx=0
    )

    return embedding_layer





def pad_collate_fn(batch, pad_index=0):
    
    texts, labels = zip(*batch)  
    lengths = torch.tensor([len(t) for t in texts], dtype=torch.long)

    padded_texts = pad_sequence(texts, batch_first=True, padding_value=pad_index)
    labels = torch.stack(labels)  

    return padded_texts, labels, lengths 


def main():
    
    tokenizer = str.split
    train_dataset_raw = NLPDataset(TRAIN_PATH, text_vocab=None, label_vocab=None, tokenizer=tokenizer)
    all_tokens = [tok for sentence in train_dataset_raw.get_all_sentences() for tok in tokenizer(sentence)]
    text_counter = Counter(all_tokens)

    
    all_labels = [instance.sentiment for instance in train_dataset_raw.instances]
    label_counter = Counter(all_labels)

    
    text_vocab = Vocab(text_counter, max_size=-1, min_freq=1)
    label_vocab = Vocab(label_counter, max_size=-1, min_freq=0)  

    
    train_dataset = NLPDataset(TRAIN_PATH, text_vocab, label_vocab, tokenizer)
    valid_dataset = NLPDataset(VALID_PATH, text_vocab, label_vocab, tokenizer)
    test_dataset = NLPDataset(TEST_PATH, text_vocab, label_vocab, tokenizer)

    
    embedding_layer = build_embedding_matrix(
        vocab=text_vocab,
        embedding_dim=300,
        embedding_path=EMBEDDING_PATH,
        init_type='pretrained'  # or 'normal'
    )

    
    BATCH_SIZE = 32  
    PAD_IDX = text_vocab.stoi["<PAD>"]

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                            collate_fn=lambda batch: pad_collate_fn(batch, pad_index=PAD_IDX))
    valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            collate_fn=lambda batch: pad_collate_fn(batch, pad_index=PAD_IDX))
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            collate_fn=lambda batch: pad_collate_fn(batch, pad_index=PAD_IDX))

    
    texts, labels, lengths = next(iter(train_loader))
    print("Sample batch:")
    print("Texts:", texts)
    print("Labels:", labels)
    print("Lengths:", lengths)

    



if __name__ == "__main__":
    main()