import torch
import torch.nn as nn
import torch
import numpy as np
from torch.utils.data import DataLoader
import argparse
from zad1 import NLPDataset, Vocab, build_embedding_matrix, pad_collate_fn, Counter
from zad2 import train, evaluate

class GRUBaseline(nn.Module):
    def __init__(self, input_dim, hidden_dim=150, num_layers=2, dropout=0.0, bidirectional=False):
        super(GRUBaseline, self).__init__()
        self.bidirectional = bidirectional
        self.gru = nn.GRU(input_size=input_dim,
                          hidden_size=hidden_dim,
                          num_layers=num_layers,
                          batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0,
                          bidirectional=bidirectional)

        rnn_output_dim = hidden_dim * (2 if bidirectional else 1)
        self.fc1 = nn.Linear(rnn_output_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x, lengths=None):
        rnn_out, _ = self.gru(x)
        last_hidden = rnn_out[:, -1, :]
        out = self.fc1(last_hidden)
        out = self.relu(out)
        out = self.fc2(out)
        return out.squeeze(1)
    

class VanillaRNN(nn.Module):
    def __init__(self, input_dim, hidden_dim=150, num_layers=2, dropout=0.0, bidirectional=False):
        super(VanillaRNN, self).__init__()
        self.rnn = nn.RNN(input_size=input_dim,
                          hidden_size=hidden_dim,
                          num_layers=num_layers,
                          batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0,
                          bidirectional=bidirectional)

        rnn_output_dim = hidden_dim * (2 if bidirectional else 1)
        self.fc1 = nn.Linear(rnn_output_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x, lengths=None):
        rnn_out, _ = self.rnn(x)
        last_hidden = rnn_out[:, -1, :]
        out = self.fc1(last_hidden)
        out = self.relu(out)
        out = self.fc2(out)
        return out.squeeze(1)


class LSTMBaseline(nn.Module):
    def __init__(self, input_dim, hidden_dim=100, num_layers=3, dropout=0.01, bidirectional=False):
        super(LSTMBaseline, self).__init__()
        self.lstm = nn.LSTM(input_size=input_dim,
                            hidden_size=hidden_dim,
                            num_layers=num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0,
                            bidirectional=bidirectional)

        rnn_output_dim = hidden_dim * (2 if bidirectional else 1)
        self.fc1 = nn.Linear(rnn_output_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x, lengths=None):
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        out = self.fc1(last_hidden)
        out = self.relu(out)
        out = self.fc2(out)
        return out.squeeze(1)




def main():

    
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=95656)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--clip", type=float, default=5.0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--embedding_path", type=str, default="vector_representation.txt")
    parser.add_argument("--embedding_dim", type=int, default=300)
    parser.add_argument("--model_type", type=str, default="lstm", choices=["gru", "rnn", "lstm"])
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--bidirectional", action="store_true")
    parser.add_argument("--hidden_dim", type=int, default=150)
    parser.add_argument("--num_layers", type=int, default=2)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    
    tokenizer = str.split
    train_dataset_raw = NLPDataset("train.csv", text_vocab=None, label_vocab=None, tokenizer=tokenizer)
    all_tokens = [tok for sentence in train_dataset_raw.get_all_sentences() for tok in tokenizer(sentence)]
    text_counter = Counter(all_tokens)

    all_labels = [instance.sentiment for instance in train_dataset_raw.instances]
    label_counter = Counter(all_labels)

    
    text_vocab = Vocab(text_counter, max_size=-1, min_freq=1)
    label_vocab = Vocab(label_counter, max_size=-1, min_freq=0)

    
    train_dataset = NLPDataset("train.csv", text_vocab, label_vocab, tokenizer)
    valid_dataset = NLPDataset("valid.csv", text_vocab, label_vocab, tokenizer)
    test_dataset = NLPDataset("test.csv", text_vocab, label_vocab, tokenizer)

    PAD_IDX = text_vocab.stoi["<PAD>"]

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              collate_fn=lambda batch: pad_collate_fn(batch, pad_index=PAD_IDX))
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False,
                              collate_fn=lambda batch: pad_collate_fn(batch, pad_index=PAD_IDX))
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             collate_fn=lambda batch: pad_collate_fn(batch, pad_index=PAD_IDX))

    
    embedding_layer = build_embedding_matrix(text_vocab, args.embedding_dim, args.embedding_path, init_type="pretrained") 
   

    
    if args.model_type == "gru":
        model = GRUBaseline(input_dim=args.embedding_dim, hidden_dim=2, num_layers=100,
                            dropout=args.dropout, bidirectional=args.bidirectional)
    elif args.model_type == "rnn":
        model = VanillaRNN(input_dim=args.embedding_dim, hidden_dim=150, num_layers=2,
                        dropout=args.dropout, bidirectional=args.bidirectional)
    elif args.model_type == "lstm":
        model = LSTMBaseline(input_dim=args.embedding_dim,
                        hidden_dim=args.hidden_dim,
                        num_layers=args.num_layers,
                        dropout=args.dropout,
                        bidirectional=args.bidirectional)
        

    
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    
    for epoch in range(args.epochs):
        train_loss = train(model, train_loader, optimizer, criterion, embedding_layer, args)
        val_loss, val_acc, val_f1, val_conf = evaluate(model, valid_loader, criterion, embedding_layer)

        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f} | Accuracy: {val_acc:.4f} | F1 Score: {val_f1:.4f}")
        print(f"Confusion Matrix: {val_conf}")

    
    test_loss, test_acc, test_f1, test_conf = evaluate(model, test_loader, criterion, embedding_layer)
    print("\nTest Evaluation:")
    print(f"Loss: {test_loss:.4f} | Accuracy: {test_acc:.4f} | F1 Score: {test_f1:.4f}")
    print(f"Confusion Matrix: {test_conf}")



if __name__ == "__main__":
    main()