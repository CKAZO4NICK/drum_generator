import os
import pickle
import torch
import torch.nn.functional as F  # <--- Додано цей імпорт
from torch.utils.data import Dataset
import numpy as np

class GuitarDrumDataset(Dataset):
    def __init__(self, batch_files, seq_length=256, augment=False):
        self.seq_length = seq_length
        self.augment = augment
        self.pairs = []
        
        for file_path in batch_files:
            if os.path.exists(file_path):
                with open(file_path, 'rb') as f:
                    data = pickle.load(f)
                    self.pairs.extend(data)
                    
        print("Завантажено пар даних: ", len(self.pairs))

    def __len__(self):
        return len(self.pairs)

    def _sparse_to_dense(self, sparse_list):
        """Перетворює список словників подій на матрицю [кроки, 128]"""
        if not sparse_list:
            return torch.zeros((1, 128), dtype=torch.float32)
            
        max_step = max(e.get('step_end', e.get('step_start', 0) + 1) for e in sparse_list)
        tensor_len = max(max_step, 1)
        
        tensor = torch.zeros((tensor_len, 128), dtype=torch.float32)
        
        for event in sparse_list:
            pitch = event.get('pitch', 0)
            start = event.get('step_start', 0)
            end = event.get('step_end', start + 1)
            
            if 0 <= pitch < 128:
                for step in range(start, end):
                    if step < tensor_len:
                        tensor[step, pitch] = 1.0
                        
        return tensor

    def __getitem__(self, idx):
        guitar, drums = self.pairs[idx]
        
        guitar_tensor = self._sparse_to_dense(guitar)
        drums_tensor = self._sparse_to_dense(drums)
        
        # Обрізаємо або доповнюємо ГІТАРУ рівно до seq_length
        if guitar_tensor.shape[0] < self.seq_length:
            pad_len = self.seq_length - guitar_tensor.shape[0]
            guitar_tensor = F.pad(guitar_tensor, (0, 0, 0, pad_len))
        else:
            guitar_tensor = guitar_tensor[:self.seq_length, :]
            
        # Обрізаємо або доповнюємо БАРАБАНИ рівно до seq_length
        if drums_tensor.shape[0] < self.seq_length:
            pad_len = self.seq_length - drums_tensor.shape[0]
            drums_tensor = F.pad(drums_tensor, (0, 0, 0, pad_len))
        else:
            drums_tensor = drums_tensor[:self.seq_length, :]

        # --- DATA AUGMENTATION (Тільки для тренувальних даних) ---
        if getattr(self, 'augment', False):
            # Зсув гітарних нот на 1 крок вліво/вправо з ймовірністю 30%
            if np.random.rand() < 0.3:
                shift = int(np.random.choice([-1, 1]))
                guitar_tensor = torch.roll(guitar_tensor, shifts=shift, dims=0)
                
            # Легке випадіння випадкових гітарних нот (Dropout нот)
            if np.random.rand() < 0.2:
                mask = (torch.rand_like(guitar_tensor) > 0.05).float()
                guitar_tensor = guitar_tensor * mask
                
        return guitar_tensor, drums_tensor