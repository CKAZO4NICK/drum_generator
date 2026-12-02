import os
import pretty_midi
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import entropy

# --- НАЛАШТУВАННЯ ---
GENERATED_MIDI = 'generated_drums_groove_v2.mid'
REFERENCE_MIDI = 'reference_human_drums.mid' # Вкажи еталонний файл, якщо є (або None)
BPM = 120 # Темп твого треку для розрахунку сітки

# Базові класи, які ми генерували
DRUM_CLASSES = {
    36: 'Kick',
    38: 'Snare',
    42: 'Hi-Hat',
    49: 'Crash',
    45: 'Tom'
}

def plot_piano_roll(midi_data, save_path="evaluation_piano_roll.png"):
    """Будує та зберігає графік Piano Roll у стилі DAW (Scatter Plot)."""
    plt.figure(figsize=(14, 6))
    
    if len(midi_data.instruments) > 0:
        drums = midi_data.instruments[0]
        
        times = []
        pitches = []
        velocities = []
        
        # Збираємо координати кожної ноти
        for note in drums.notes:
            if note.pitch in DRUM_CLASSES:
                times.append(note.start)
                pitches.append(note.pitch)
                velocities.append(note.velocity)
                
        # Будуємо графік (квадратні маркери, як у MIDI-редакторі)
        sc = plt.scatter(times, pitches, c=velocities, cmap='magma', 
                         s=130, marker='s', edgecolors='black', vmin=30, vmax=127)
        
        plt.yticks(list(DRUM_CLASSES.keys()), list(DRUM_CLASSES.values()))
        plt.xlabel("Час (секунди)")
        plt.ylabel("Інструменти")
        plt.title("Piano Roll згенерованої партії ударних (DAW View)")
        plt.colorbar(sc, label='Velocity (Сила удару)')
        plt.grid(True, axis='x', linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"[*] Графік Piano Roll збережено у: {save_path}")

def plot_velocity_distribution(midi_data, save_path="velocity_dist.png"):
    """Будує гістограму розподілу Velocity (Humanization)."""
    velocities = []
    if len(midi_data.instruments) > 0:
        for note in midi_data.instruments[0].notes:
            velocities.append(note.velocity)
            
    plt.figure(figsize=(8, 5))
    plt.hist(velocities, bins=20, color='teal', edgecolor='black', alpha=0.7)
    plt.title("Розподіл швидкості ударів (Velocity Distribution)")
    plt.xlabel("Velocity (0 - 127)")
    plt.ylabel("Кількість ударів")
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"[*] Графік розподілу Velocity збережено у: {save_path}")

def calculate_pitch_class_entropy(midi_data):
    """Рахує ентропію (різноманітність) використання барабанів."""
    counts = {note: 0 for note in DRUM_CLASSES.keys()}
    total_notes = 0
    
    if len(midi_data.instruments) > 0:
        for note in midi_data.instruments[0].notes:
            if note.pitch in counts:
                counts[note.pitch] += 1
                total_notes += 1
                
    if total_notes == 0:
        return 0.0
        
    probabilities = [c / total_notes for c in counts.values()]
    # Ентропія за Шенноном
    ent = entropy(probabilities, base=2)
    return ent, counts

def calculate_timing_deviation(midi_data, bpm):
    """Рахує мікро-зсуви (Humanization) від ідеальної сітки 16-х нот."""
    step_sec = 60.0 / (bpm * 4) # Довжина однієї 16-ї ноти в секундах
    deviations = []
    
    if len(midi_data.instruments) > 0:
        for note in midi_data.instruments[0].notes:
            # Знаходимо найближчу ідеальну позицію на сітці
            ideal_pos = round(note.start / step_sec) * step_sec
            dev_ms = abs(note.start - ideal_pos) * 1000 # Відхилення у мілісекундах
            deviations.append(dev_ms)
            
    if not deviations:
        return 0.0
        
    return np.mean(deviations)

def calculate_overlap(gen_midi_data, ref_midi_path, tolerance=0.05):
    """Порівнює збіги з еталонним MIDI (з похибкою tolerance у секундах)."""
    if not os.path.exists(ref_midi_path):
        return None
        
    ref_midi = pretty_midi.PrettyMIDI(ref_midi_path)
    if len(ref_midi.instruments) == 0 or len(gen_midi_data.instruments) == 0:
        return 0.0
        
    gen_notes = gen_midi_data.instruments[0].notes
    ref_notes = ref_midi.instruments[0].notes
    
    matches = 0
    for g_note in gen_notes:
        for r_note in ref_notes:
            # Якщо збігається інструмент і час удару дуже близький
            if g_note.pitch == r_note.pitch and abs(g_note.start - r_note.start) <= tolerance:
                matches += 1
                break # Удар знайдено, переходимо до наступного
                
    overlap_percent = (matches / len(ref_notes)) * 100 if len(ref_notes) > 0 else 0
    return overlap_percent

def main():
    print(f"\n--- АНАЛІЗ ЗГЕНЕРОВАНОЇ ПАРТІЇ ({GENERATED_MIDI}) ---")
    
    if not os.path.exists(GENERATED_MIDI):
        print(f"Помилка: Файл {GENERATED_MIDI} не знайдено.")
        return

    # Завантажуємо MIDI
    midi_data = pretty_midi.PrettyMIDI(GENERATED_MIDI)
    
    # 1. Якісні (візуальні) метрики
    plot_piano_roll(midi_data, "evaluation_piano_roll.png")
    plot_velocity_distribution(midi_data, "evaluation_velocity.png")
    
    # 2. Кількісні метрики
    ent, class_counts = calculate_pitch_class_entropy(midi_data)
    mean_dev_ms = calculate_timing_deviation(midi_data, BPM)
    
    print("\n[ КІЛЬКІСНІ МЕТРИКИ ]")
    print(f"1. Polyphony / Pitch Class Entropy: {ent:.4f} біт")
    print("   (Розподіл ударів: " + ", ".join([f"{DRUM_CLASSES[k]}: {v}" for k, v in class_counts.items()]) + ")")
    print(f"2. Timing Deviation (Мікро-зсуви): {mean_dev_ms:.2f} мс (в середньому від ідеальної сітки)")
    
    if REFERENCE_MIDI and os.path.exists(REFERENCE_MIDI):
        overlap = calculate_overlap(midi_data, REFERENCE_MIDI)
        print(f"3. Overlap / Groove Similarity: {overlap:.2f}% збігу з еталонним треком")
    else:
        print("3. Overlap / Groove Similarity: [Пропущено] (Еталонний файл не вказано або не знайдено)")

    print("-" * 50)
    print("Аналіз завершено. Усі метрики та графіки готові для звіту магістерської роботи.")

if __name__ == "__main__":
    main()