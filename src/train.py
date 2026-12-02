import os
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

from dataset import GuitarDrumDataset
from model import DrumGenerator

def map_drums_to_classes(drums_128):
    mapped = torch.zeros(drums_128.size(0), drums_128.size(1), 5, device=drums_128.device)
    mapped[:, :, 0] = torch.clamp(drums_128[:, :, 35] + drums_128[:, :, 36], max=1.0) # Kick
    mapped[:, :, 1] = torch.clamp(drums_128[:, :, 38] + drums_128[:, :, 40], max=1.0) # Snare
    mapped[:, :, 2] = torch.clamp(drums_128[:, :, 42] + drums_128[:, :, 44] + drums_128[:, :, 46], max=1.0) # Hi-Hat
    mapped[:, :, 3] = torch.clamp(drums_128[:, :, 49] + drums_128[:, :, 51] + drums_128[:, :, 55] + drums_128[:, :, 57], max=1.0) # Cymbals
    mapped[:, :, 4] = torch.clamp(drums_128[:, :, 41] + drums_128[:, :, 43] + drums_128[:, :, 45] + drums_128[:, :, 47] + drums_128[:, :, 50], max=1.0) # Toms
    return mapped

def train_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Пристрій для навчання: {device}")

    model = DrumGenerator().to(device)
    epochs = 12  # Дамо трохи більше епох завдяки аугментації
    batch_size = 16
    learning_rate = 0.001

    pos_weight = torch.tensor([10.0, 10.0, 10.0, 12.0, 12.0]).to(device) 
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    batch_files = sorted(glob.glob('checkpoints/temp_batch_*.pkl'))[:15]
    
    full_dataset = GuitarDrumDataset(batch_files, seq_length=256, augment=True)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    print("Початок навчання 5-класової BiLSTM з Data Augmentation...")
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        for guitar, drums in train_loader:
            guitar = guitar.to(device)
            drums_classes = map_drums_to_classes(drums.to(device))
            
            optimizer.zero_grad()
            outputs = model(guitar)
            loss = criterion(outputs, drums_classes)
            
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)

        model.eval()
        val_loss = 0.0
        all_preds, all_targets = [], []

        with torch.no_grad():
            for guitar, drums in val_loader:
                guitar = guitar.to(device)
                drums_classes = map_drums_to_classes(drums.to(device))
                
                outputs = model(guitar)
                loss = criterion(outputs, drums_classes)
                val_loss += loss.item()

                probs = torch.sigmoid(outputs)
                preds = (probs > 0.5).float()
                
                all_preds.append(preds.cpu().numpy().flatten())
                all_targets.append(drums_classes.cpu().numpy().flatten())

        avg_val_loss = val_loss / len(val_loader)
        y_pred = np.concatenate(all_preds)
        y_true = np.concatenate(all_targets)

        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        print(f"Епоха [{epoch+1}/{epochs}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | F1: {f1:.4f} | Rec: {rec:.4f}", flush=True)

    os.makedirs('checkpoints', exist_ok=True)
    torch.save(model.state_dict(), 'checkpoints/drum_model1.pt')
    print("Навчання з аугментацією завершено успішно.")

if __name__ == "__main__":
    train_model()