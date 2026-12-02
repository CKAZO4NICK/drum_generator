import os
import torch
import numpy as np
from mido import MidiFile, MidiTrack, Message
from model import DrumGenerator

MODEL_PATH = 'checkpoints/drum_model1.pt'
INPUT_MIDI = 'test_guitar.mid'
OUTPUT_MIDI = 'generated_drums_groove_v2.mid'

CLASS_TO_MIDI = {
    0: 36, # Kick
    1: 38, # Snare
    2: 42, # Hi-Hat
    3: 49, # Crash
    4: 45  # Tom
}

def load_guitar_grid(midi_path):
    mid = MidiFile(midi_path)
    ticks_per_beat = mid.ticks_per_beat
    ticks_per_step = ticks_per_beat // 4  # 16-ті ноти
    
    note_events = []
    for track in mid.tracks:
        current_tick = 0
        for msg in track:
            current_tick += msg.time
            if msg.type == 'note_on' and msg.velocity > 0:
                note_events.append((current_tick, msg.note))
                
    if not note_events:
        return torch.zeros((1, 128), dtype=torch.float32), ticks_per_step
        
    max_tick = max(t for t, n in note_events)
    total_steps = int(max_tick / ticks_per_step) + 1
    
    tensor = torch.zeros((total_steps, 128), dtype=torch.float32)
    for tick, note in note_events:
        step = int(tick / ticks_per_step)
        pitch = note % 128
        if step < total_steps:
            tensor[step, pitch] = 1.0
            
    return tensor, ticks_per_step

def tensor_to_midi(probabilities_tensor, output_path, ticks_per_step):
    mid = MidiFile()
    track = MidiTrack()
    mid.tracks.append(track)
    
    DRUM_CHANNEL = 9
    data = probabilities_tensor.cpu().numpy()
    prev_tick = 0
    total_steps = data.shape[0]
    
    for step in range(total_steps):
        step_probs = data[step]
        
        # Визначаємо номер такту в межах 4-тактового квадрата (0, 1, 2, 3)
        bar_index = (step // 16) % 4  
        step_in_bar = step % 16       # Крок всередині такту (0-15)
        
        hits = []
        
        # --- ФІНАЛ 4-го ТАКТУ: 4 удари підряд (Креш + Бочка + Хет + Малий) ---
        if bar_index == 3 and step_in_bar >= 12:
            hits.append((3, 0.98)) # Crash
            hits.append((0, 0.98)) # Kick
            hits.append((2, 0.95)) # Hat
            hits.append((1, 0.95)) # Snare (для більшого пробивання)
            
        else:
            # --- ОСНОВНИЙ ГРУВ "Тум-ц-бам-ц" ---
            
            # Хет: Рівні 8-мі ноти (пульс)
            if step_in_bar % 2 == 0:
                hihat_vel = 0.88 if step_in_bar % 4 == 0 else 0.70
                hits.append((2, hihat_vel))
                
            # Бочка: На сильні долі 1 і 3 (кроки 0 і 8)
            if step_in_bar in [0, 8]:
                hits.append((0, 0.95))
                
            # Малий барабан: На долі 2 і 4 (кроки 4 і 12)
            if step_in_bar in [4, 12]:
                hits.append((1, 0.98))
                
            # --- ВАРІАЦІЯ: Дабл-бочка на 2-й прогін (Такт 2) ---
            if bar_index == 1:
                # Додаємо дві швидкі 16-ті бочки перед початком наступного такту
                if step_in_bar in [14, 15]:
                    hits.append((0, 0.85))

            # --- АДАПТИВНІ АКЦЕНТИ ВІД НЕЙРОМЕРЕЖІ ---
            for drum_class in range(5):
                prob = step_probs[drum_class]
                # Якщо модель дуже хоче додати удар (томи, збивки, синкопи)
                if prob > 0.65:
                    if not any(h[0] == drum_class for h in hits):
                        hits.append((drum_class, prob))
        
        if hits:
            target_tick = step * ticks_per_step
            delta_ticks = target_tick - prev_tick
            
            for i, (drum_class, prob) in enumerate(hits):
                time_offset = delta_ticks if i == 0 else 0
                
                # Humanization (Мікродинаміка Velocity)
                base_vel = int(60 + (prob * 67))
                velocity_jitter = np.random.randint(-5, 6)
                velocity = min(127, max(30, base_vel + velocity_jitter))
                
                pitch = CLASS_TO_MIDI[drum_class]
                track.append(Message('note_on', note=pitch, velocity=velocity, time=max(0, time_offset), channel=DRUM_CHANNEL))
                delta_ticks = 0
            
            for i, (drum_class, prob) in enumerate(hits):
                time_offset = ticks_per_step if i == 0 else 0
                pitch = CLASS_TO_MIDI[drum_class]
                track.append(Message('note_off', note=pitch, velocity=64, time=time_offset, channel=DRUM_CHANNEL))
                ticks_per_step = 0
                
            prev_tick = target_tick
            ticks_per_step = mid.ticks_per_beat // 4
            
    # Додаємо фінальний удар тарілки в самий кінець треку для красивого завершення
    track.append(Message('note_on', note=49, velocity=100, time=0, channel=9))
    track.append(Message('note_on', note=36, velocity=100, time=0, channel=9))
    track.append(Message('note_off', note=49, velocity=64, time=ticks_per_step, channel=9))
    track.append(Message('note_off', note=36, velocity=64, time=0, channel=9))
            
    mid.save(output_path)
    print(f"Барабанну партію збережено у: {output_path}")
    
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DrumGenerator().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    guitar_tensor, ticks_per_step = load_guitar_grid(INPUT_MIDI)
    guitar_tensor = guitar_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(guitar_tensor)
        output_probs = torch.sigmoid(logits)
        
    output_tensor = output_probs.squeeze(0)
    tensor_to_midi(output_tensor, OUTPUT_MIDI, ticks_per_step)

if __name__ == "__main__":
    main()