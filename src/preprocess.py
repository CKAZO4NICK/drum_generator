import os
import pickle
from tqdm import tqdm
from parser import MIDIParser

def process_midi_dataset(midi_folder, output_path="checkpoints/processed_data.pkl"):
    parser = MIDIParser()
    temp_files = []
    batch_size_save = 5000  # Зберігаємо на диск кожні 5000 успішних фрагментів
    dataset_pairs = []
    
    midi_files = []
    for root, _, files in os.walk(midi_folder):
        for file in files:
            if file.endswith(('.mid', '.MIDI', '.midi')):
                midi_files.append(os.path.join(root, file))
                
    print(f"Знайдено MIDI-файлів: {len(midi_files)}")
    
    batch_counter = 0
    for idx, file_path in enumerate(tqdm(midi_files, desc="Парсинг MIDI")):
        guitar_notes, drum_notes = parser.parse_midi_file(file_path)
        
        if not guitar_notes or not drum_notes:
            continue
            
        q_guitar = parser.quantize_notes(guitar_notes, subdivision=16)
        q_drum = parser.quantize_notes(drum_notes, subdivision=16)
        
        seq_length = 256
        max_step = max(
            max([n['step_end'] for n in q_guitar], default=0),
            max([n['step_end'] for n in q_drum], default=0)
        )
        
        for start_step in range(0, max_step, seq_length):
            end_step = start_step + seq_length
            
            chunk_guitar = [
                {**n, 'step_start': n['step_start'] - start_step, 'step_end': n['step_end'] - start_step}
                for n in q_guitar if start_step <= n['step_start'] < end_step
            ]
            chunk_drum = [
                {**n, 'step_start': n['step_start'] - start_step, 'step_end': n['step_end'] - start_step}
                for n in q_drum if start_step <= n['step_start'] < end_step
            ]
            
            if chunk_guitar and chunk_drum:
                dataset_pairs.append((chunk_guitar, chunk_drum))
                
        # Якщо назбирали достатньо у пам'яті — зкидуємо у тимчасовий файл на диск і очищаємо RAM
        if len(dataset_pairs) >= batch_size_save:
            temp_path = f"checkpoints/temp_batch_{batch_counter}.pkl"
            os.makedirs('checkpoints', exist_ok=True)
            with open(temp_path, 'wb') as f:
                pickle.dump(dataset_pairs, f)
            temp_files.append(temp_path)
            dataset_pairs = [] # Очищаємо оперативну пам'ять!
            batch_counter += 1

    # Зберігаємо залишок
    if dataset_pairs:
        temp_path = f"checkpoints/temp_batch_{batch_counter}.pkl"
        os.makedirs('checkpoints', exist_ok=True)
        with open(temp_path, 'wb') as f:
            pickle.dump(dataset_pairs, f)
        temp_files.append(temp_path)

    # Об'єднуємо всі тимчасові файли в один фінальний кеш
    print("Об'єднання проміжних даних у фінальний датасет...")
    all_pairs = []
    for tf in temp_files:
        with open(tf, 'rb') as f:
            all_pairs.extend(pickle.load(f))
        os.remove(tf) # Видаляємо тимчасовий файлик

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'wb') as f:
        pickle.dump(all_pairs, f)
        
    print(f"Успішно опрацьовано та збережено {len(all_pairs)} навчальних фрагментів у '{output_path}'")

if __name__ == "__main__":
    target_folder = "data/raw_midis/lmd_matched"
    if os.path.exists(target_folder):
        process_midi_dataset(target_folder)
    else:
        print(f"Створи папку '{target_folder}' та закинь туди MIDI-файли!")