import torch.nn as nn
import torch
import argparse
import numpy as np
from zad1 import NLPDataset, build_embedding_matrix, pad_collate_fn, Vocab, Counter
from torch.utils.data import DataLoader

TRAIN_PATH = 'train.csv'
VALID_PATH = 'valid.csv'
TEST_PATH = 'test.csv'
EMBEDDING_PATH = 'vector_representation.txt'

class MeanPoolingBaseline(nn.Module):
    def __init__(self, embedding_dim=300):
        super(MeanPoolingBaseline, self).__init__()
        self.fc1 = nn.Linear(embedding_dim, 150)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(150, 150)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(150, 1)

    def forward(self, x, lengths):
        mask = (x != 0).any(dim=-1).float()  
        sum_embeddings = x.sum(dim=1)
        valid_counts = mask.sum(dim=1).unsqueeze(1)  
        mean_pooled = sum_embeddings / valid_counts.clamp(min=1e-8)

        x = self.fc1(mean_pooled)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        return self.fc3(x).squeeze(1)  

def binary_accuracy(preds, labels):
    preds = torch.round(torch.sigmoid(preds))
    correct = (preds == labels).sum().item()
    return correct / len(labels)


def f1_score(preds, labels):
    preds = torch.round(torch.sigmoid(preds))
    tp = ((preds == 1) & (labels == 1)).sum().item()
    fp = ((preds == 1) & (labels == 0)).sum().item()
    fn = ((preds == 0) & (labels == 1)).sum().item()

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    return f1


def confusion_matrix(preds, labels):
    preds = torch.round(torch.sigmoid(preds))
    tp = ((preds == 1) & (labels == 1)).sum().item()
    tn = ((preds == 0) & (labels == 0)).sum().item()
    fp = ((preds == 1) & (labels == 0)).sum().item()
    fn = ((preds == 0) & (labels == 1)).sum().item()
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn}


def train(model, dataloader, optimizer, criterion, embedding_layer, args):
    model.train()
    total_loss = 0

    for batch in dataloader:
        texts, labels, lengths = batch
        embedded = embedding_layer(texts) 

        model.zero_grad()
        logits = model(embedded, lengths)
        loss = criterion(logits, labels.float())

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def evaluate(model, dataloader, criterion, embedding_layer):   
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            
            texts, labels, lengths = batch
            embedded = embedding_layer(texts)
            logits = model(embedded, lengths)
            loss = criterion(logits, labels.float())

            total_loss += loss.item()
            all_preds.append(logits)
            all_labels.append(labels)

    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    acc = binary_accuracy(all_preds, all_labels)
    f1 = f1_score(all_preds, all_labels)
    conf = confusion_matrix(all_preds, all_labels)

    return total_loss / len(dataloader), acc, f1, conf



def main():
    

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=912)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--clip", type=float, default=5.0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--embedding_dim", type=int, default=300)
    parser.add_argument("--init_type", type=str, default="pretrained", choices=["pretrained", "normal"])
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    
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

    PAD_IDX = text_vocab.stoi["<PAD>"]

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              collate_fn=lambda batch: pad_collate_fn(batch, pad_index=PAD_IDX))
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False,
                              collate_fn=lambda batch: pad_collate_fn(batch, pad_index=PAD_IDX))
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             collate_fn=lambda batch: pad_collate_fn(batch, pad_index=PAD_IDX))

    
    embedding_layer = build_embedding_matrix(
        vocab=text_vocab,
        embedding_dim=args.embedding_dim,
        embedding_path=EMBEDDING_PATH,
        init_type=args.init_type
    )

    
    model = MeanPoolingBaseline(embedding_dim=args.embedding_dim)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    
    for epoch in range(args.epochs):
        train_loss = train(model, train_loader, optimizer, criterion, embedding_layer, args)
        val_loss, val_acc, val_f1, val_conf = evaluate(model, valid_loader, criterion, embedding_layer)

        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f} | Accuracy: {val_acc:.4f} | F1 Score: {val_f1:.4f}")
        print(f"Confusion Matrix: {val_conf}")

    # Final evaluation on train set
    train_loss, train_acc, train_f1, train_conf = evaluate(model, train_loader, criterion, embedding_layer)
    print("\nFinal Train Evaluation:")
    print(f"Accuracy: {train_acc:.4f} | F1: {train_f1:.4f}")
    print(f"Confusion Matrix: {train_conf}")


if __name__ == "__main__":
    main()
